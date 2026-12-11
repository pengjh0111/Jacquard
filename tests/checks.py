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
    k = spec.routing.top_k
    logits = reference.router_logits(x[:valid], w_router, spec.routing.logits_dtype)
    sorted_logits = logits.sort(descending=True).values
    kth = sorted_logits[:, k - 1].abs()
    ulp = torch.nextafter(kth, torch.full_like(kth, float("inf"))).float() - kth.float()
    delta = 2 * ulp
    selected = ids[:valid].long()
    torch.testing.assert_close(ids[valid:], torch.full_like(ids[valid:], -1), rtol=0, atol=0)
    torch.testing.assert_close(weights[valid:], torch.zeros_like(weights[valid:]), rtol=0, atol=0)
    assert bool(torch.all((0 <= selected) & (selected < spec.num_experts)))
    ordered_ids = selected.sort(dim=1).values
    assert bool(torch.all(ordered_ids[:, 1:] != ordered_ids[:, :-1]))
    logits = logits.float()
    chosen = logits.gather(1, selected)
    threshold = sorted_logits[:, k - 1].float()
    assert bool(torch.all(chosen >= threshold[:, None] - delta[:, None]))
    excluded = logits.scatter(1, selected, float("-inf"))
    assert bool(torch.all(excluded <= threshold[:, None] + delta[:, None]))
    assert bool(torch.all(chosen[:, :-1] >= chosen[:, 1:] - delta[:, None]))
    score = logits.double().softmax(dim=1).gather(1, selected)
    if spec.routing.renorm:
        score = score / score.sum(dim=1, keepdim=True)
    torch.testing.assert_close(weights[:valid], score.float(), rtol=1e-2, atol=1e-4)
