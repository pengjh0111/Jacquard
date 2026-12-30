"""Host-side and PyTorch reference operations for tests."""

import operator

import torch
import torch.nn.functional as F
from torch import Tensor

from .spec import MoESpec


def moe_experts(
    spec: MoESpec, x: Tensor, topk_ids: Tensor, topk_weights: Tensor, weights: dict[str, Tensor]
) -> Tensor:
    ops = {"mul": operator.mul, "add": operator.add, "sigmoid": torch.sigmoid, "silu": F.silu}

    def project(rows: Tensor, expert: int, prefix: str) -> Tensor:
        def linear(x: Tensor, name: str) -> Tensor:
            return F.linear(x.float(), weights[prefix + name][expert].float())

        values = [linear(rows, "gate"), linear(rows, "up")]
        for op, args in spec.activation.instructions:
            values.append(ops[op](*(values[a] for a in args)))
        return linear(values[-1].to(x.dtype), "down")

    slots = x.new_empty((*topk_ids.shape, x.size(1)), dtype=torch.float32)
    for e in range(spec.num_experts):
        row, j = torch.where(topk_ids == e)
        if row.numel():
            slots[row, j] = project(x[row], e, "")
    y = (slots * topk_weights[..., None]).sum(dim=1)
    if spec.shared_intermediate:
        y += project(x, 0, "shared_")
    return y.to(x.dtype)
