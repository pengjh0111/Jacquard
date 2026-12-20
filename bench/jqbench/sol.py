from math import ceil

import torch
from jacquard import MoESpec, RoutingMode
from jacquard.reference import TORCH_DTYPES


def traffic(spec: MoESpec, ids: torch.Tensor, splits: int) -> dict:
    valid, k = ids.shape
    selected = ids[ids >= 0]
    pairs = selected.numel()
    active = selected.unique().numel()
    h, i, e = spec.hidden, spec.intermediate, spec.num_experts
    size = TORCH_DTYPES[spec.dtype].itemsize
    weights = 3 * h * size * (active * i + (spec.shared.intermediate if spec.shared else 0))
    extra = 2 * (pairs * i * size + (pairs + (valid if spec.shared else 0)) * h * size)
    io = 2 * valid * h * size
    if spec.routing.mode == RoutingMode.internal:
        weights += e * h * size
        io += valid * k * 8
        extra += 2 * splits * valid * e * 4
    return {
        "active_experts": active,
        "weight_bytes": weights,
        "sol_bytes": weights + io,
        "jq_extra_bytes": extra,
    }


def layer_count(l2: int, weight_bytes: float) -> int:
    return min(16, max(2, ceil(4 * l2 / weight_bytes)))
