import pytest
import torch
from jacquard.tools.plancheck import check
from test_moe_layer import check_internal, inputs


@pytest.mark.parametrize(
    "options",
    [
        {
            "compile": {
                "kernel": {"warpgroups": 2},
                "fragments": {"capacity": 1},
                "prefix": {"pages": 1},
            }
        },
        {"compile": {"pdl": False, "pool": {"window": 3}}},
        {
            "compile": {"kernel": {"max_parts": 3}, "inbox": {"capacity": 256}},
            "runtime": {"tables": {"sigma": 1 << 16}},
        },
    ],
)
def test_worker_configuration(build_engine, device, options):
    engine, block = build_engine("synthetic", True, schedule=options)
    x, count = inputs(block, 127, device, skew=True)
    first = engine.forward(0, x, count)
    check_internal(first, x, block, len(x))
    plan = engine.dump_plan(len(x), dict(hidden=x, valid_tokens=count))
    check(plan)
    assert torch.equal(first[0], plan["output"])
