"""BF16 eager per-expert loop using torch.where and linear."""

import torch
from torch.nn import functional as F


def experts(x, ids, weights, w13, w2):
    result = x.new_empty((*ids.shape, x.shape[-1]))
    for e in range(len(w13)):
        token, k = torch.where(ids == e)
        if token.numel():
            gate, up = F.linear(x[token], w13[e]).chunk(2, -1)
            result[token, k] = F.linear(F.silu(gate) * up, w2[e])
    return (result * weights[..., None]).sum(1).to(x.dtype)
