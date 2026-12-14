import os

import jacquard as jq
import torch
from checks import assert_routing_valid
from transformers import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock


def test_reference_agrees_with_hf():
    value = os.getenv("JQ_TEST_DEVICE", "cuda:0")
    device = torch.device(f"cuda:{value}" if value.isdecimal() else value)
    torch.manual_seed(123)
    config = Qwen3MoeConfig(
        hidden_size=256,
        moe_intermediate_size=128,
        num_experts=16,
        num_experts_per_tok=4,
        norm_topk_prob=True,
    )
    hf = Qwen3MoeSparseMoeBlock(config).to(device=device, dtype=torch.bfloat16).eval()
    block = jq.from_qwen3_moe(hf)
    x = torch.randn(7, 256, dtype=torch.bfloat16, device=device)
    with torch.inference_mode():
        expected, _ = hf(x.unsqueeze(0))
        actual, ids, weights = block(x)
    assert_routing_valid(ids, weights, x, block.jq_w_router, block.spec, x.size(0))
    expected = expected.squeeze(0).float()
    torch.testing.assert_close(
        actual.float(), expected, rtol=3e-2, atol=3e-2 * float(expected.abs().max())
    )


def test_router_rounding_boundary():
    from jacquard.reference import router_bounds, router_validity
    from jacquard.spec import DType

    x = torch.ones((1, 2), dtype=torch.bfloat16)
    w = torch.tensor([[1, 0], [1, 2**-8], [0, 0]], dtype=torch.bfloat16)
    lo, hi = router_bounds(x, w, DType.bf16)
    assert lo.tolist() == [[1, 1, 0]]
    assert hi.tolist() == [[1, 1 + 2**-7, 0]]
    for expert, expected in enumerate([True, True, False]):
        legal, scores = router_validity(
            torch.tensor([[expert]]), torch.ones(1, 1), x, w, DType.bf16, True
        )
        assert bool(legal) == expected
        assert bool(scores)
    legal, scores = router_validity(
        torch.tensor([[1]]), torch.tensor([[0.7]]), x, w[[0, 0]], DType.bf16, True
    )
    assert not legal.item() and not scores.item()
