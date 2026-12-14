import jacquard as jq
import pytest
import torch
from checks import assert_close_to_reference, assert_routing_valid
from jacquard import reference


def inputs(block, valid, device, skew=False, seed=121):
    spec = block.spec
    bucket = jq.bucket_for(valid, spec.buckets)
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.full((bucket, spec.hidden), float("nan"), dtype=block.jq_w13.dtype, device=device)
    x[:valid].normal_(generator=gen)
    if skew:
        x[:valid, 0] = 5
    return x, torch.tensor(valid, dtype=torch.int32, device=device)


def check_experts(out, x, ids, weights, block, valid):
    ref = reference.moe_experts(
        x[:valid],
        ids[:valid],
        weights[:valid],
        block.jq_w13,
        block.jq_w2,
        block.jq_ws13,
        block.jq_ws2,
    )
    assert_close_to_reference(out[:valid], ref, block.spec.dtype)
    torch.testing.assert_close(out[valid:], torch.zeros_like(out[valid:]), rtol=0, atol=0)


def check_internal(result, x, block, valid):
    out, ids, weights = result
    assert_routing_valid(ids, weights, x, block.jq_w_router, block.spec, valid)
    check_experts(out, x, ids, weights, block, valid)


@pytest.mark.parametrize("skew", [False, True], ids=["natural", "skew"])
@pytest.mark.parametrize(
    ("name", "valid"),
    [("qwen3", n) for n in (1, 7, 64, 256)] + [("small_f16", n) for n in (1, 7, 64)],
)
def test_internal(build_engine, device, name, valid, skew):
    engine, block = build_engine(name, skew)
    x, count = inputs(block, valid, device, skew)
    check_internal(engine.forward(0, x, count), x, block, valid)


@pytest.mark.parametrize("routing", ["uniform", "skew", "missing"])
@pytest.mark.parametrize("valid", [1, 16, 100])
def test_external(build_engine, device, valid, routing):
    engine, block = build_engine("shared_ext")
    x, count = inputs(block, valid, device)
    k, e = block.spec.routing.top_k, block.spec.num_experts
    ids = torch.full((x.shape[0], k), -1, dtype=torch.int32, device=device)
    ids[:valid] = torch.arange(k, device=device)[None, :]
    if routing != "skew":
        ids[:valid] = (ids[:valid] + torch.arange(valid, device=device)[:, None]) % e
    if routing == "missing":
        ids[:valid:2, 0] = -1
    weights = torch.full(ids.shape, 1 / k, dtype=torch.float32, device=device)
    out = engine.forward_routed(0, x, ids, weights, count)
    check_experts(out, x, ids, weights, block, valid)


def test_multichain(build_engine, device):
    engine, block = build_engine(
        "qwen3", True, buckets=(64,), overrides={"warps.compute_reserve_regs": 224}
    )
    x, count = inputs(block, 64, device, True)
    check_internal(engine.forward(0, x, count), x, block, 64)


def test_determinism(build_engine, device):
    engine, block = build_engine("small_f16")
    x, count = inputs(block, 7, device)
    first = engine.forward(0, x, count)
    second = engine.forward(0, x, count)
    for left, right in zip(first, second, strict=True):
        assert torch.equal(left.view(torch.uint8), right.view(torch.uint8))


def test_debug(build_engine, device):
    engine, block = build_engine("small_f16", debug=True)
    x, count = inputs(block, 7, device)
    result = engine.forward(0, x, count)
    engine.synchronize()
    check_internal(result, x, block, 7)


def test_trace(build_engine, device, tmp_path):
    import json

    from jacquard.tools.trace import to_chrome

    engine, block = build_engine("small_f16", trace=True)
    x, count = inputs(block, 7, device)
    engine.forward(0, x, count)
    records = engine.read_trace()
    manifest = engine.artifact.manifest
    assert records.size > 0
    index = manifest["buckets"].index(len(x))
    assert set(records["config"]) == {index}
    kernel = manifest["kernels"][index]
    markers = {m["name"]: m["id"] for m in manifest["markers"]}
    kinds = {item["id"] for item in kernel["opcodes"]}
    assert set(records["kind"].tolist()) <= kinds | set(markers.values())
    assert set(markers.values()) <= set(records["kind"])
    plans = records[records["kind"] == markers["plan_done"]]
    assert sorted(plans["sm"]) == list(range(kernel["grid"]))
    for field in ("wait_channel_cycles", "wait_event_cycles"):
        assert (records[field] <= records["cycles"]).all()
    path = tmp_path / "timeline.json"
    to_chrome(records, manifest, path)
    assert len(json.loads(path.read_text())["traceEvents"]) == len(records)
