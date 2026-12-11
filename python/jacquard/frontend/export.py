"""Capture the custom MoE operator graph."""

import torch
from torch.export import ExportedProgram

from ..reference import TORCH_DTYPES
from ..spec import RoutingMode
from .module import JqMoEBlock


def export(block: JqMoEBlock) -> ExportedProgram:
    spec = block.spec
    parameter = block.jq_w13
    x = torch.empty((2, spec.hidden), dtype=TORCH_DTYPES[spec.dtype], device=parameter.device)
    args = (x,)
    if spec.routing.mode == RoutingMode.external:
        shape = (2, spec.routing.top_k)
        args += (x.new_empty(shape, dtype=torch.int32), x.new_empty(shape, dtype=torch.float32))
    tokens = torch.export.Dim("tokens", min=2, max=max(3, spec.buckets[-1]))
    return torch.export.export(
        block, args, dynamic_shapes=tuple({0: tokens} for _ in args), strict=False
    )
