"""Exercise the actual worker kernel with both sources of routing decisions."""

import jacquard as jq
import pytest
import torch
from conftest import SPECS
from jacquard.runtime import weights_from_block
from jacquard.tools.plancheck import check
from jqbench.engines import routed
from jqbench.routing import make_ids
from test_moe_layer import check_experts, check_internal, inputs

LENGTHS = (1, 2, 3, 4, 8, 16, 24, 32, 64, 128, 200, 256, 512, 700, 1024)
ROUTES = ("natural", "uniform", "zipf:1.2", "hot:8", "all-same")


@pytest.fixture(scope="module")
def matrix(device):
    spec = SPECS["qwen3"]
    block = jq.JqMoEBlock.random(spec, device, seed=13)
    engines = {}
    for mode in ("internal", "external"):
        artifact = jq.compile(routed(spec, mode), device=device.index)
        engine = jq.Engine(artifact, device.index)
        engine.set_layer(0, weights_from_block(block, artifact.manifest))
        engines[mode] = engine
    return engines, block


@pytest.mark.parametrize("b", LENGTHS)
@pytest.mark.parametrize("dist", ROUTES)
def test_plan_matrix(matrix, device, b, dist):
    engines, block = matrix
    x, valid = inputs(block, b, device)
    args = dict(hidden=x, valid_tokens=valid)
    if dist == "natural":
        engine = engines["internal"]
        result = engine.forward(0, x, valid)
        check_internal(result, x, block, b)
        expected = result[0]

        def call():
            return engine.forward(0, x, valid)[0]
    else:
        engine = engines["external"]
        k = block.spec.routing.top_k
        ids = (
            torch.arange(k, dtype=torch.int32).repeat(b, 1)
            if dist == "all-same"
            else make_ids(dist, b, block.spec.num_experts, k, 7)
        ).to(device)
        weights = torch.full_like(ids, 1 / k, dtype=torch.float32)
        args.update(topk_ids=ids, topk_weights=weights)

        def call():
            return engine.forward_routed(0, x, ids, weights, valid)

        expected = call()
        check_experts(expected, x, ids, weights, block, b)
    plan = engine.dump_plan(b, args)
    check(plan)

    def verify(output):
        assert torch.equal(output.view(torch.uint8), expected.view(torch.uint8))

    verify(plan["output"])
    for _ in range(19):
        verify(call())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    for _ in range(20):
        graph.replay()
        verify(output)
