"""Check scaled FP8 layers of two model families on one GPU."""

import os

import jacquard as jq
import pytest
import torch
from checks import E4M3_TOLERANCE, assert_close_to_reference
from jacquard import MoESpec, reference
from torch import Tensor

LAYERS = {"qwen": ("JQ_QWEN3_30B_A3B_PATH", 0), "glm": ("JQ_GLM_4_5_AIR_PATH", 1)}


@pytest.fixture(scope="module", params=LAYERS)
def fp8_layer(request: pytest.FixtureRequest) -> tuple[MoESpec, dict[str, Tensor]]:
    path, layer = LAYERS[request.param]
    spec, load = jq.from_checkpoint(os.environ[path], layer=layer, ranks=1)
    return spec, {key: w.cuda() for key, w in load(rank=0).items()}


# The hbm path pulls rows on one GPU as well, so it covers the pull before any peer is involved.
@pytest.mark.parametrize("tile", ["64x256:direct", "128x256:direct", "64x256:hbm", "128x256:hbm"])
def test_fp8(fp8_layer: tuple[MoESpec, dict[str, Tensor]], tile: str) -> None:
    torch.manual_seed(17)
    spec, weights = fp8_layer
    engine = jq.Engine(jq.compile(spec, gpu="sm90", tile=tile))
    engine.set_layer(0, weights)
    for tokens in (1, 64, 1024):
        x = torch.randn(tokens, spec.hidden, dtype=torch.bfloat16, device="cuda")
        logits, ids = torch.randn(tokens, spec.num_experts, device="cuda").topk(spec.top_k)
        args = x, ids.int(), logits.softmax(1)
        expected = reference.moe_experts(spec, *args, weights)
        assert_close_to_reference(engine.forward(0, *args), expected, E4M3_TOLERANCE)
