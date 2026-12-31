"""MoE conformance assertions shared by integration tests."""

from torch import Tensor

# Hopper cuts e4m3 products and their sums to 14 bits (DeepSeek-V3 report, section 3.5.2). Some
# intermediate values then land on the next e4m3 code. In a simulation of this a correct row is 0.3%
# to 0.8% away on average and 3% at worst.
E4M3_TOLERANCE = 5e-2


def assert_close_to_reference(out: Tensor, ref: Tensor, tolerance: float = 1e-2) -> None:
    """Compare row by row, so that a token with large values cannot hide a wrong one."""
    if out.shape != ref.shape or out.dtype != ref.dtype:
        raise AssertionError(f"got {out.dtype} {out.shape}, expected {ref.dtype} {ref.shape}")
    ref = ref.float()
    error = (out.float() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-30)
    wrong = (~(error <= tolerance)).nonzero().flatten()
    if wrong.numel():
        raise AssertionError(
            f"{wrong.numel()} of {error.numel()} rows differ, first {wrong[:8].tolist()}, "
            f"relative L2 error {error[wrong[:8]].tolist()}, tolerance {tolerance}"
        )
