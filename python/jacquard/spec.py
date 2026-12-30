"""Immutable layer and encoding descriptions, independent of storage."""

import operator
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import torch
import torch.nn.functional as F
from torch import Tensor, fx


class DType(str, Enum):
    bf16 = "bf16"
    e4m3 = "e4m3"


@dataclass(frozen=True)
class Encoding:
    dtype: DType
    scale: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if self.dtype is DType.bf16 and self.scale is None:
            return
        if self.dtype is DType.e4m3 and self.scale and len(self.scale) == 2 and min(self.scale) > 0:
            return
        raise ValueError(f"Encoding: unsupported {self.dtype} scale {self.scale}")


@dataclass(frozen=True)
class ScalarExpr:
    # Operands are indices into the inputs followed by earlier results.
    instructions: tuple[tuple[str, tuple[int, ...]], ...]

    arity: int = 2

    @classmethod
    def trace(cls, fn: Callable[..., Tensor]) -> "ScalarExpr":
        ops = {F.silu: "silu", operator.mul: "mul", operator.add: "add", torch.sigmoid: "sigmoid"}
        slots: dict[fx.Node, int] = {}
        steps = []
        for node in fx.symbolic_trace(fn).graph.nodes:
            if node.op == "placeholder":
                slots[node] = len(slots)
            elif node.op == "call_function" and node.target in ops:
                if any(arg not in slots for arg in node.args) or node.kwargs.get("inplace"):
                    raise ValueError(f"activation: unsupported arguments {node}")
                steps.append((ops[node.target], tuple(slots[a] for a in node.args)))
                slots[node] = len(slots)
            elif (
                node.op == "output"
                and steps
                and len(slots) - len(steps) in (1, 2)
                and slots.get(node.args[0]) == len(slots) - 1
            ):
                return cls(tuple(steps), len(slots) - len(steps))
            else:
                raise ValueError(f"activation: unsupported operation {node.target}")
        raise ValueError("activation: missing output")


@dataclass(frozen=True)
class MoESpec:
    hidden: int
    intermediate: int
    num_experts: int
    top_k: int
    activation: ScalarExpr
    weight: Encoding
    act: Encoding
    shared_intermediate: int | None
    ranks: int
    placement: tuple[tuple[int, ...], ...]
    max_tokens: int

    def __post_init__(self) -> None:
        for dim in (self.hidden, self.intermediate, self.shared_intermediate):
            if dim is not None and (dim <= 0 or dim % 128):
                raise ValueError(f"MoESpec: expected full 128-channel pages, got {dim}")
        if not 0 < self.top_k <= self.num_experts or self.ranks < 1 or self.max_tokens < 1:
            raise ValueError(
                f"MoESpec: invalid top_k={self.top_k}, experts={self.num_experts}, "
                f"ranks={self.ranks}, max_tokens={self.max_tokens}"
            )
        if any(len(hosts) > 1 for hosts in self.placement):
            raise ValueError("MoESpec: expert replicas require dynamic scheduling")
        if len(self.placement) != self.num_experts or any(
            not hosts or len(set(hosts)) != len(hosts) or min(hosts) < 0 or max(hosts) >= self.ranks
            for hosts in self.placement
        ):
            raise ValueError(f"MoESpec: invalid placement {self.placement} for {self.ranks} ranks")
