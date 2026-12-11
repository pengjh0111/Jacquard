"""A parameter-bound MoE layer for export."""

import math

import torch
from torch import Tensor, nn

from ..reference import TORCH_DTYPES
from ..spec import MoESpec, RoutingMode, SpecError
from . import ops


class JqMoEBlock(nn.Module):
    def __init__(
        self,
        spec: MoESpec,
        w13: Tensor,
        w2: Tensor,
        *,
        w_router: Tensor | None = None,
        ws13: Tensor | None = None,
        ws2: Tensor | None = None,
    ) -> None:
        super().__init__()
        spec.validate()
        self.spec = spec
        shapes = self._shapes(spec)
        for name, tensor in dict(w13=w13, w2=w2, w_router=w_router, ws13=ws13, ws2=ws2).items():
            expected = shapes.get(name)
            if tensor is None and expected is None:
                self.register_parameter(f"jq_{name}", None)
            elif (
                tensor is None
                or tuple(tensor.shape) != expected
                or tensor.dtype != TORCH_DTYPES[spec.dtype]
            ):
                got = None if tensor is None else (tuple(tensor.shape), tensor.dtype)
                raise SpecError(f"JqMoEBlock {name} expects {expected} {spec.dtype}, got {got}")
            else:
                self.register_parameter(f"jq_{name}", nn.Parameter(tensor, requires_grad=False))

    @staticmethod
    def _shapes(spec: MoESpec) -> dict[str, tuple[int, ...]]:
        h, i, e = spec.hidden, spec.intermediate, spec.num_experts
        shapes = {"w13": (e, 2 * i, h), "w2": (e, h, i)}
        if spec.routing.mode == RoutingMode.internal:
            shapes["w_router"] = (e, h)
        if spec.shared is not None:
            size = spec.shared.intermediate
            shapes.update(ws13=(2 * size, h), ws2=(h, size))
        return shapes

    @classmethod
    def random(cls, spec: MoESpec, device: torch.device | str, seed: int) -> "JqMoEBlock":
        spec.validate()
        generator = torch.Generator(device=device).manual_seed(seed)
        weights = {
            name: torch.randn(
                shape, generator=generator, device=device, dtype=TORCH_DTYPES[spec.dtype]
            )
            / math.sqrt(shape[-1])
            for name, shape in cls._shapes(spec).items()
        }
        return cls(spec, **weights)

    @classmethod
    def meta(cls, spec: MoESpec) -> "JqMoEBlock":
        spec.validate()
        weights = {
            name: torch.empty(shape, device="meta", dtype=TORCH_DTYPES[spec.dtype])
            for name, shape in cls._shapes(spec).items()
        }
        return cls(spec, **weights)

    def forward(
        self, x: Tensor, topk_ids: Tensor | None = None, topk_weights: Tensor | None = None
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        routing = self.spec.routing
        internal = routing.mode == RoutingMode.internal
        if internal:
            topk_ids, topk_weights = ops.router_topk(
                x,
                self.jq_w_router,
                routing.top_k,
                routing.score.value,
                routing.renorm,
                routing.logits_dtype.value,
            )
        elif topk_ids is None or topk_weights is None:
            raise SpecError("JqMoEBlock external routing requires topk_ids and topk_weights")
        out = ops.moe_experts(
            x,
            topk_ids,
            topk_weights,
            self.jq_w13,
            self.jq_w2,
            self.jq_ws13,
            self.jq_ws2,
            self.spec.activation.value,
        )
        return (out, topk_ids, topk_weights) if internal else out
