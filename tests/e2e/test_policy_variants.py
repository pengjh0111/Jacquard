import pytest
from test_moe_layer import check_internal, inputs


@pytest.mark.parametrize(("groups", "rows"), [(1, 64), (3, 192)])
@pytest.mark.parametrize("valid", [7, 256])
def test_warp_groups(build_engine, device, groups, rows, valid):
    overrides = {"warps.compute_wgs": groups, "tile.bm": rows}
    engine, block = build_engine("qwen3", True, overrides=overrides)
    x, count = inputs(block, valid, device, skew=True)
    check_internal(engine.forward(0, x, count), x, block, valid)


def test_pipeline_depth(build_engine, device):
    overrides = {"pipeline.weight_stages": 2, "pipeline.act_stages": 2}
    engine, block = build_engine("small_f16", overrides=overrides)
    x, count = inputs(block, 64, device)
    check_internal(engine.forward(0, x, count), x, block, 64)
