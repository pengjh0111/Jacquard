"""Run unequal K panels in one entry and inspect both phase extents."""

import jacquard as jq
import torch
from conftest import SPECS
from jacquard.runtime import weights_from_block
from jacquard.tools.plancheck import check
from jqbench.engines import routed
from test_plan_matrix import prepare


def test_phase_pages(device):
    spec = routed(SPECS["synthetic"], "external")
    options = {
        "capabilities.groups": 2,
        "capabilities.mma_groups": 1,
        "capabilities.active": 1,
        "capabilities.widths": (8,),
    }
    schedule = jq.compile(spec, device=device.index, policy_overrides=options).schedule
    built = schedule["compile"]
    pool = built["pool"]
    pool.update(page_k=[128, 64], unit_bytes=2048, slot_bytes=2 * 128 * 128)
    for mode in built["modes"]:
        mode["activation_bytes"] = mode["slots"] * 128 * 8 * 2
    artifact = jq.compile(spec, device=device.index, policy_overrides=options, schedule=schedule)
    block = jq.JqMoEBlock.random(spec, device, seed=13)
    engine = jq.Engine(artifact, device.index)
    engine.set_layer(0, weights_from_block(block, artifact.manifest))
    for b, dist in ((1, "uniform"), (65, "zipf:1.2"), (127, "hot:8")):
        _, args, _, expected = prepare(({"external": engine}, block), device, b, dist)
        plan = engine.dump_plan(b, args)
        check(plan)
        assert plan["page_k"] == [128, 64]
        assert torch.equal(plan["output"].view(torch.uint8), expected.view(torch.uint8))
