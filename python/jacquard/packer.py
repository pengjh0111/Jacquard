"""Convert logical linear weights to the manifest's TMA layouts."""

from typing import Any

import torch
from torch import Tensor

from .reference import TORCH_DTYPES
from .spec import DType, SpecError


def pack(entry: dict[str, Any], tensor: Tensor, device: torch.device | str | int) -> Tensor:
    expected_shape = tuple(entry["shape"])
    expected_dtype = TORCH_DTYPES[DType(entry["dtype"])]
    if tuple(tensor.shape) != expected_shape or tensor.dtype != expected_dtype:
        raise SpecError(
            f"packer {entry['name']} expected shape {expected_shape}, dtype {expected_dtype}; "
            f"got {tuple(tensor.shape)}, {tensor.dtype}"
        )
    source = tensor.detach().to(device=device).contiguous()
    if entry["layout"] == "gate_up_interleave":
        *prefix, rows, cols = source.shape
        group = entry["group"]
        if group < 1 or rows % (2 * group):
            raise SpecError(
                f"packer {entry['name']} cannot interleave {rows} rows in groups of {group}"
            )
        gate, up = source.chunk(2, dim=-2)
        groups = (*prefix, rows // (2 * group), group, cols)
        source = torch.stack((gate.reshape(groups), up.reshape(groups)), dim=-3)
    elif entry["layout"] != "row_major":
        raise SpecError(f"packer {entry['name']} unsupported layout {entry['layout']!r}")
    shape = entry["tma"]
    return source.reshape(shape["rows"], shape["cols"])
