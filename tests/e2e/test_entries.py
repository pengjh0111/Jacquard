"""Test both sides of a code-budget split on one persistent engine."""

import jacquard as jq
import pytest
import torch
from conftest import SPECS
from jacquard.runtime import weights_from_block
from jacquard.tools.plancheck import check
from test_moe_layer import check_internal, inputs


def test_distinct_entries(device):
    spec = SPECS["synthetic"]
    block = jq.JqMoEBlock.random(spec, device, seed=17)
    # Keep this test independent of measured device prices.
    schedule = {
        "compile": {
            "variants": [
                dict(family="row", N=n, S=s) for n, s in [(8, 1), (8, 2), (16, 1), (16, 2), (32, 1)]
            ],
            "entries": [{"end": 8, "widths": [8]}, {"end": max(spec.buckets), "widths": [16, 32]}],
        },
        "runtime": {
            "tables": {
                "strategy": [
                    {
                        "end": max(spec.buckets),
                        "width": 8,
                        "S": 1,
                        "kind": "resident",
                        "resident_width": 8,
                        "outer_width": 8,
                    },
                    {
                        "end": max(spec.buckets),
                        "width": 16,
                        "S": 2,
                        "kind": "outer",
                        "resident_width": 0,
                        "outer_width": 16,
                    },
                ]
            }
        },
    }
    artifact = jq.compile(
        spec,
        device=device.index,
        schedule=schedule,
    )
    engine = jq.Engine(artifact, device.index)
    engine.set_layer(0, weights_from_block(block, artifact.manifest))
    assert [k["interval"] for k in artifact.manifest["kernels"]] == [[1, 8], [9, max(spec.buckets)]]
    for b in (8, 9, 127, 1):
        x, count = inputs(block, b, device)
        plan = engine.dump_plan(b, dict(hidden=x, valid_tokens=count))
        check(plan)
        assert {r["width"] for r in plan["leases"]} == {8 if b <= 8 else 16}
        result = engine.forward(0, x, count)
        assert torch.equal(plan["output"], result[0])
        check_internal(result, x, block, b)
    with pytest.raises(jq.CompileError, match="unavailable in entry"):
        engine.set_runtime_schedule({"ablation": {"strategy": "resident"}})


@pytest.mark.parametrize("form", ["gemv", "mma"])
def test_split_router(device, form):
    spec = SPECS["synthetic"]
    block = jq.JqMoEBlock.random(spec, device, seed=17)
    artifact = jq.compile(
        spec, device=device.index, schedule={"compile": {"route": {"form": form, "splits": 2}}}
    )
    engine = jq.Engine(artifact, device.index)
    engine.set_layer(0, weights_from_block(block, artifact.manifest))
    for b in (1, 17, 300):
        x, count = inputs(block, b, device)
        first = engine.forward(0, x, count)
        check_internal(first, x, block, b)
        plan = engine.dump_plan(b, dict(hidden=x, valid_tokens=count))
        check(plan)
        assert torch.equal(plan["output"], first[0])
