"""MoE conformance assertions shared by integration tests."""

import torch
from jacquard import reference
from jacquard.spec import DType, MoESpec
from torch import Tensor


def assert_close_to_reference(out: Tensor, ref: Tensor, dtype: DType) -> None:
    rtol = 1e-2 if dtype == DType.bf16 else 2e-3
    torch.testing.assert_close(
        out.float(), ref.float(), rtol=rtol, atol=rtol * float(ref.abs().max())
    )


def assert_routing_valid(
    ids: Tensor, weights: Tensor, x: Tensor, w_router: Tensor, spec: MoESpec, valid: int
) -> None:
    torch.testing.assert_close(ids[valid:], torch.full_like(ids[valid:], -1), rtol=0, atol=0)
    torch.testing.assert_close(weights[valid:], torch.zeros_like(weights[valid:]), rtol=0, atol=0)
    assert ids.shape[1] == spec.routing.top_k
    experts, scores = reference.router_validity(
        ids[:valid],
        weights[:valid],
        x[:valid],
        w_router,
        spec.routing.logits_dtype,
        spec.routing.renorm,
    )
    assert experts.all(), f"invalid router sets at {torch.where(~experts)[0].tolist()}"
    assert scores.all(), f"invalid router weights at {torch.where(~scores)[0].tolist()}"
