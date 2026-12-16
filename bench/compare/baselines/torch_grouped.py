"""Stable device permutation, torch grouped_mm, SwiGLU and a second grouped_mm."""

import torch
from torch.nn import functional as F


def group(x, ids, experts):
    flat = ids.flatten()
    perm = flat.argsort(stable=True)
    counts = torch.zeros(experts, dtype=torch.int32, device=x.device)
    counts.scatter_add_(0, flat.long(), torch.ones_like(flat))
    return perm, counts, x.index_select(0, perm // ids.shape[1])


def combine(y, perm, weights):
    result = torch.empty_like(y).index_copy_(0, perm, y)
    return (result.view(*weights.shape, -1) * weights[..., None]).sum(1).to(y.dtype)


def experts(x, ids, weights, w13, w2):
    mm = F.grouped_mm if hasattr(F, "grouped_mm") else torch._grouped_mm
    perm, counts, inputs = group(x, ids, len(w13))
    offs = counts.cumsum(0, dtype=torch.int32)
    gate, up = mm(inputs, w13.transpose(1, 2), offs=offs).chunk(2, -1)
    y = mm(F.silu(gate) * up, w2.transpose(1, 2), offs=offs)
    return combine(y, perm, weights)
