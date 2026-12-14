import pytest
from test_moe_layer import check_internal, inputs


@pytest.mark.parametrize(("groups", "states"), [(2, 2), (3, 1)])
@pytest.mark.parametrize("valid", [7, 256])
def test_warp_groups(build_engine, device, groups, states, valid):
    overrides = {"warps.compute_wgs": groups, "states.per_wg": states, "act.pair_min_n": 512}
    engine, block = build_engine("qwen3", True, buckets=(8, 256), overrides=overrides)
    x, count = inputs(block, valid, device, skew=True)
    check_internal(engine.forward(0, x, count), x, block, valid)


def test_pipeline_depth(build_engine, device):
    overrides = {"ring.min_depth": 2, "ring.act_depth": 2}
    engine, block = build_engine("small_f16", overrides=overrides)
    x, count = inputs(block, 64, device)
    check_internal(engine.forward(0, x, count), x, block, 64)
