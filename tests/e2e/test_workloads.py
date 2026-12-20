"""Run every secondary workload on both controller configurations."""

import jacquard as jq
import pytest
import torch
from compare.workloads import SPECS
from jacquard.runtime import weights_from_block
from jacquard.tools.plancheck import check
from jqbench.engines import routed
from test_plan_matrix import ROUTES, prepare


@pytest.fixture(scope="module", params=list(SPECS)[1:])
def workload(request, device):
    spec = jq.MoESpec.from_json(SPECS[request.param])
    block = jq.JqMoEBlock.random(spec, device, seed=13)
    return spec, block


@pytest.fixture(scope="module", params=[0, 1])
def controllers(request):
    return request.param


@pytest.fixture(scope="module", params=["internal", "external"])
def configured(request, workload, controllers, device):
    spec, block = workload
    mode = request.param
    artifact = jq.compile(
        routed(spec, mode),
        device=device.index,
        policy_overrides={"capabilities.controllers": controllers},
    )
    if controllers == 1:
        for kernel in artifact.manifest["kernels"]:
            usage = kernel["resources"]
            assert (
                usage["stack_bytes"] == usage["spill_store_bytes"] == usage["spill_load_bytes"] == 0
            ), (spec, mode, usage)
    engine = jq.Engine(artifact, device.index)
    engine.set_layer(0, weights_from_block(block, artifact.manifest))
    return {mode: engine}, block


@pytest.mark.parametrize("b", [1, 16, 64, 256, 1024])
def test_workload(configured, device, b, compare_controllers):
    distributions = ROUTES[:1] if "internal" in configured[0] else ROUTES[1:]
    for dist in distributions:
        engine, args, call, expected = prepare(configured, device, b, dist)
        plan = engine.dump_plan(b, args)
        check(plan)
        compare_controllers(configured[1].spec.to_json(), dist, b, engine, expected)
        assert torch.equal(plan["output"].view(torch.uint8), expected.view(torch.uint8))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay = call()
        for _ in range(20):
            graph.replay()
            assert torch.equal(replay.view(torch.uint8), expected.view(torch.uint8))
            assert torch.equal(call().view(torch.uint8), expected.view(torch.uint8))
