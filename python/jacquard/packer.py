"""Interleave gate and up fragments in the order consumed by the MMA epilogue."""

import torch
from torch import Tensor


def pack(gate: Tensor, up: Tensor, group: int) -> Tensor:
    if gate.shape != up.shape or gate.dtype != up.dtype or group < 1 or gate.size(-2) % group:
        raise ValueError(f"packer: invalid gate/up {gate.shape}, {up.shape}, group={group}")
    shape = (*gate.shape[:-2], gate.size(-2) // group, group, gate.size(-1))
    return torch.stack((gate.reshape(shape), up.reshape(shape)), dim=-3).flatten(-4, -2)
