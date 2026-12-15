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
    overrides = {"ring.min_depth": 2, "ring.act_depth": 2, "kernel.act.warps": 2}
    engine, block = build_engine("small_f16", overrides=overrides)
    x, count = inputs(block, 64, device)
    check_internal(engine.forward(0, x, count), x, block, 64)


def test_resident_activation(build_engine, device):
    import torch

    def run(mode):
        engine, block = build_engine(
            "qwen3",
            buckets=(8,),
            overrides={
                "kernel.act.mode.w13": mode,
                "kernel.act.mode.w2": mode,
                "kernel.depth": 2,
                "kernel.pair": 2,
            },
            debug=True,
        )
        x, count = inputs(block, 7, device)
        result = engine.forward(0, x, count)
        engine.synchronize()
        return result

    for x, y in zip(run("stream"), run("resident"), strict=True):
        assert torch.equal(x, y)
