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


def prepare(matrix, device, b, dist):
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
    return engine, args, call, expected


@pytest.mark.parametrize("b", LENGTHS)
@pytest.mark.parametrize("dist", ROUTES)
def test_plan_matrix(matrix, device, b, dist):
    engine, args, call, expected = prepare(matrix, device, b, dist)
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


@pytest.mark.parametrize("dist", ROUTES)
def test_activation_invariance(matrix, device, dist):
    b = 64
    engine, args, call, _ = prepare(matrix, device, b, dist)
    original = engine.runtime_schedule()
    end = engine.artifact.schedule["limits"]["max_tokens"]
    # Keep N and row boundaries identical, including on forced resident tiles.
    fixed = {
        "tables": {
            "strategy": [
                {
                    "end": end,
                    "width": 8,
                    "S": 1,
                    "kind": "stream",
                    "resident_width": 8,
                    "outer_width": 8,
                }
            ],
            "sigma": 1 << 16,
        }
    }
    expected = None
    try:
        engine.set_runtime_schedule(fixed)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = call()
        for code, strategy in enumerate(("stream", "outer", "resident", "permute")):
            engine.set_runtime_schedule({"ablation": {"strategy": strategy}})
            graph.replay()
            plan = engine.dump_plan(b, args)
            check(plan)
            assert {r["strategy"] for r in plan["leases"] if not r["projection"]} == {code}
            if expected is None:
                expected = output.clone()
            assert torch.equal(output.view(torch.uint8), expected.view(torch.uint8))
            assert torch.equal(plan["output"].view(torch.uint8), expected.view(torch.uint8))
    finally:
        engine.set_runtime_schedule(original)


def test_mode_transitions(matrix, device):
    engine, args, call, expected = prepare(matrix, device, 128, "zipf:1.2")
    base = engine.runtime_schedule()
    entries = engine.artifact.schedule["compile"]["variants"]
    gains = [5 if item["S"] == 2 else -5 for item in entries]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    try:
        # A single worker sees the complete mix. Keep all cuts on row edges.
        loads = [0] + [100000000] * (len(base["tables"]["static_load"]) - 1)
        engine.set_runtime_schedule(
            {"tables": {"mode": gains, "static_load": loads}, "mode_hysteresis": 0}
        )
        for force in ("compute", "stream", "auto"):
            engine.set_runtime_schedule({"ablation": {"mode": force}})
            graph.replay()
            assert torch.equal(output.view(torch.uint8), expected.view(torch.uint8))
            plan = engine.dump_plan(len(args["hidden"]), args)
            check(plan)
            changes = [r for r in plan["leases"] if r["switch_ns"]]
            if force == "auto":
                assert changes
                assert {r["mode"] for r in plan["leases"]} == {0, 1}
                assert all(r["issue_ns"] <= r["switch_ns"] <= r["start_ns"] for r in changes)
            else:
                assert not changes
                assert all(r["mode"] == int(force == "stream") for r in plan["leases"])
            assert torch.equal(plan["output"].view(torch.uint8), expected.view(torch.uint8))
    finally:
        engine.set_runtime_schedule(base)
