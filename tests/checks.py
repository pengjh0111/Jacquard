"""MoE conformance assertions shared by integration tests."""

import torch
from jacquard.spec import DType
from torch import Tensor


def assert_close_to_reference(out: Tensor, ref: Tensor, dtype: DType) -> None:
    rtol = 1e-2 if dtype == DType.bf16 else 2e-3
    torch.testing.assert_close(
        out.float(), ref.float(), rtol=rtol, atol=rtol * float(ref.abs().max())
    )
