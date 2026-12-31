"""Host-side and PyTorch reference operations for tests."""

import operator

import torch
import torch.nn.functional as F
from torch import Tensor

from .spec import DType, MoESpec


def quantize_rows(x: Tensor, cols: int) -> Tensor:
    """Return rows after a trip through e4m3 with one scale per `cols` channels.

    bf16 rows hold many exact ties, so this follows the kernel operation by operation. Dividing by a
    Python number would multiply by its rounded inverse on CUDA.
    """
    pages = x.float().unflatten(-1, (-1, cols))
    peak = pages.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    scale = peak / torch.full_like(peak, 448)
    return ((pages * scale.reciprocal()).to(torch.float8_e4m3fn).float() * scale).flatten(-2)


def moe_experts(
    spec: MoESpec, x: Tensor, topk_ids: Tensor, topk_weights: Tensor, weights: dict[str, Tensor]
) -> Tensor:
    ops = {"mul": operator.mul, "add": operator.add, "sigmoid": torch.sigmoid, "silu": F.silu}

    def encode(rows: Tensor) -> Tensor:
        if spec.act.dtype is DType.e4m3:
            return quantize_rows(rows, spec.act.scale[1])
        return rows.to(x.dtype)

    def project(rows: Tensor, expert: int, prefix: str) -> Tensor:
        def linear(x: Tensor, name: str) -> Tensor:
            w = weights[prefix + name][expert].float()
            if spec.weight.scale:
                scale = weights[prefix + name + "_scale"][expert]
                m, n = spec.weight.scale
                w = w * scale.repeat_interleave(m, 0).repeat_interleave(n, 1)[:, : w.size(1)]
            return F.linear(encode(x).float(), w)

        values = list(linear(rows, "w13").chunk(spec.activation.arity, dim=-1))
        for op, args in spec.activation.instructions:
            values.append(ops[op](*(values[a] for a in args)))
        return linear(values[-1], "w2").to(x.dtype)

    slots = x.new_empty((*topk_ids.shape, x.size(1)))
    for e in range(spec.num_experts):
        row, j = torch.where(topk_ids == e)
        if row.numel():
            slots[row, j] = project(x[row], e, "")
    y = (slots.float() * topk_weights[..., None]).sum(dim=1)
    if spec.shared_intermediate:
        y += project(x, 0, "s")
    return y.to(x.dtype)
