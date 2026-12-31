"""Host-side and PyTorch reference operations for tests."""

import operator

import torch
import torch.nn.functional as F
from torch import Tensor

from .spec import MoESpec


def quantize(rows: Tensor, width: int) -> tuple[Tensor,Tensor]:
    pages=rows.float().unflatten(-1,(-1,width))
    scale=pages.abs().amax(-1)/448
    normal=pages/scale.masked_fill(scale==0,1).unsqueeze(-1)
    return normal.to(torch.float8_e4m3fn).float(),scale

def moe_experts(
    spec: MoESpec, x: Tensor, topk_ids: Tensor, topk_weights: Tensor, weights: dict[str, Tensor]
) -> Tensor:
    ops = {"mul": operator.mul, "add": operator.add, "sigmoid": torch.sigmoid, "silu": F.silu}

    def project(rows: Tensor, expert: int, prefix: str) -> Tensor:
        def linear(x: Tensor, name: str) -> Tensor:
            matrix=weights[prefix+name][expert]
            if not spec.act.scale:
                return F.linear(x.float(),matrix.float())
            width=spec.act.scale[1]
            q,s=quantize(x,width)
            w=matrix.float().unflatten(-1,(-1,width))
            factors=weights[prefix+name+"_scale"][expert]
            partial=torch.bmm(q.transpose(0,1),w.permute(1,2,0)).transpose(0,1)
            if spec.weight.scale[0]==1:
                return (partial*s.unsqueeze(-1)).sum(1)*factors.T
            ws=factors.repeat_interleave(spec.weight.scale[0],0).T
            return (partial*(s.unsqueeze(-1)*ws)).sum(1)

        values = list(linear(rows, "w13").chunk(spec.activation.arity, dim=-1))
        for op, args in spec.activation.instructions:
            values.append(ops[op](*(values[a] for a in args)))
        hidden=values[-1] if spec.act.scale else values[-1].to(x.dtype)
        return linear(hidden, "w2").to(x.dtype)

    slots = x.new_empty((*topk_ids.shape, x.size(1)))
    for e in range(spec.num_experts):
        row, j = torch.where(topk_ids == e)
        if row.numel():
            slots[row, j] = project(x[row], e, "")
    y = (slots.float() * topk_weights[..., None]).sum(dim=1)
    if spec.shared_intermediate:
        y += project(x, 0, "s")
    return y.to(x.dtype)
