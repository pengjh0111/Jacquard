"""DeepGEMM m_grouped_bf16_gemm_nt_masked with one padded row range per expert."""

import deep_gemm
import torch
from torch.nn import functional as F

from .torch_grouped import combine, group


def experts(x, ids, weights, w13, w2):
    e = len(w13)
    perm, counts, inputs = group(x, ids, e)
    # Each token visits an expert at most once. Pad the M dimension to a full tile.
    capacity = ((len(x) + 127) // 128) * 128
    expert = ids.flatten().index_select(0, perm).long()
    row = torch.arange(len(perm), device=x.device) - (counts.cumsum(0) - counts)[expert]
    padded = x.new_empty((e, capacity, x.shape[1]))
    padded[expert, row] = inputs

    def mm(a, w):
        out = x.new_empty((e, capacity, w.shape[1]))
        deep_gemm.m_grouped_bf16_gemm_nt_masked(a, w, out, counts, (ids.numel() + e - 1) // e)
        return out

    gate, up = mm(padded, w13).chunk(2, -1)
    return combine(mm(F.silu(gate) * up, w2)[expert, row], perm, weights)
