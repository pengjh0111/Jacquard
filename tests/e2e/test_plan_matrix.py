"""Check all 2,400 device plans in Prompt 3 section 17.3."""

from dataclasses import replace
from itertools import product

import jacquard as jq
import pytest
import torch
from conftest import SPECS
from jacquard.runtime import weights_from_block
from jacquard.tools.plancheck import check
from jqbench.engines import routed
from jqbench.routing import make_ids
from test_moe_layer import inputs

BUCKETS = (1, 8, 64, 256, 1024)
DISTRIBUTIONS = ("natural", "uniform", "zipf:1.2", "hot:8", "all-same")


@pytest.fixture(scope="module", params=["qwen3", "synthetic"])
def matrix(request, device):
    spec = replace(SPECS[request.param], buckets=BUCKETS)
    block = jq.JqMoEBlock.random(spec, device, seed=13)
    engines = {}
    for mode in ("internal", "external"):
        cfg = {
            "kernel": {"widths": [8, 16, 32, 64], "pair": 1, "page_k": 64, "depth": 2},
            "claims": {"enabled": True},
        }
        artifact = jq.compile(
            routed(spec, mode), device=device.index, debug=True, schedule={"all": {"compile": cfg}}
        )
        engine = jq.Engine(artifact, device.index)
        engine.set_layer(0, weights_from_block(block, artifact.manifest))
        engines[mode] = engine
    return engines, block


@pytest.mark.parametrize("b", BUCKETS)
@pytest.mark.parametrize("dist", DISTRIBUTIONS)
def test_plan_matrix(matrix, device, b, dist):
    engines, block = matrix
    x, valid = inputs(block, b, device)
    args = dict(hidden=x, valid_tokens=valid)
    if dist == "natural":
        engine = engines["internal"]

        def call():
            return engine.forward(0, x, valid)[0]
    else:
        engine = engines["external"]
        k = block.spec.routing.top_k
        ids = (
            torch.arange(k, dtype=torch.int32).repeat(b, 1)
            if dist == "all-same"
            else make_ids(dist, b, block.spec.num_experts, k, 7)
        )
        ids = ids.to(device)
        weights = torch.full_like(ids, 1 / k, dtype=torch.float32)
        args.update(topk_ids=ids, topk_weights=weights)

        def call():
            return engine.forward_routed(0, x, ids, weights, valid)

    baseline = None
    for order, traversal, phi, ahead, cut in product(
        ("phase", "merged"), ("spatial", "temporal"), (0, 0.1, 0.5), (0, 1), (False, True)
    ):
        runtime = dict(
            order=order,
            traversal=traversal,
            partition={"rule": "cost"},
            claims={"lookahead": ahead, "phi": {"w13": phi, "w2": phi}},
            snap={"global": 0 if cut else 1},
        )
        engine.set_runtime_schedule(b, runtime)
        plan = engine.dump_plan(b, args)
        check(plan)
        output = plan["output"].view(torch.uint8)
        if baseline is None:
            baseline = output
        assert torch.equal(output, call().view(torch.uint8) if cut else baseline), runtime


# Pairwise binary choices across the two issue depths, producers, placements,
# traversal, PDL and partition rules. Column masks select independent parities.
@pytest.mark.parametrize("mode", ["internal", "external"])
def test_uncut_schedule_invariance(device, mode):
    from test_moe_layer import check_experts, check_internal

    spec = routed(replace(SPECS["synthetic"], buckets=(64,)), mode)
    block = jq.JqMoEBlock.random(spec, device, seed=34)
    x, valid = inputs(block, 61, device)
    k = spec.routing.top_k
    ids = make_ids("uniform", 64, spec.num_experts, k, 7).to(device)
    weights = torch.full_like(ids, 1 / k, dtype=torch.float32)

    def run(schedule):
        artifact = jq.compile(spec, device=device.index, schedule=schedule)
        engine = jq.Engine(artifact, device.index)
        engine.set_layer(0, weights_from_block(block, artifact.manifest))
        if mode == "internal":
            return engine.forward(0, x, valid)
        return (engine.forward_routed(0, x, ids, weights, valid),)

    baseline = run(None)
    if mode == "internal":
        check_internal(baseline, x, block, 61)
    else:
        check_experts(baseline[0], x, ids, weights, block, 61)
    for i in range(8):
        a, b, c, d, e, f, g = [(i & mask).bit_count() % 2 for mask in range(1, 8)]
        cfg = {
            "kernel": {
                "depth": 3,
                "page_k": 64,
                "widths": [8, 24, 32],
                "pair": 1 + a,
                "mma_inflight": 1 + b,
                "act": {"depth": 3, "warps": 1 + c},
                "pdl": bool(d),
            },
            "static": {"placement": ["packed", "lpt"][e]},
        }
        runtime = {
            "traversal": ["spatial", "temporal"][f],
            "partition": {"rule": ["cost", "equal_pages"][g]},
        }
        result = run({"all": {"compile": cfg, "runtime": runtime}})
        for original, changed in zip(baseline, result, strict=True):
            assert torch.equal(original.view(torch.uint8), changed.view(torch.uint8)), (mode, i)
