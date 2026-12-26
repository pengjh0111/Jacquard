from dataclasses import replace

import jacquard as jq
import pytest
import torch
from checks import assert_close_to_reference, assert_routing_valid
from conftest import SPECS
from jacquard import reference
from jacquard.runtime import weights_from_block
from jqbench.routing import make_ids


def inputs(block, valid, device, skew=False, seed=121):
    spec = block.spec
    length = max(valid, 1)
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.full((length, spec.hidden), float("nan"), dtype=block.jq_w13.dtype, device=device)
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
    [("qwen3", n) for n in (1, 7, 64, 100, 256, 300, 512, 1000, 1024)]
    + [("synthetic", n) for n in (1, 2, 7, 64, 100, 300)],
)
def test_internal(build_engine, device, name, valid, skew):
    engine, block = build_engine(name, skew)
    x, count = inputs(block, valid, device, skew)
    first = engine.forward(0, x, count)
    check_internal(first, x, block, valid)
    for a, b in zip(first, engine.forward(0, x, count), strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize("routing", ["uniform", "zipf:1.2", "hot:8", "all-same", "missing"])
@pytest.mark.parametrize("valid", [1, 7, 16, 100])
def test_external(build_engine, device, valid, routing):
    engine, block = build_engine("shared_ext")
    x, count = inputs(block, valid, device)
    k, e = block.spec.routing.top_k, block.spec.num_experts
    ids = torch.full((x.shape[0], k), -1, dtype=torch.int32, device=device)
    if routing == "all-same":
        ids[:valid] = torch.arange(k, device=device)
    else:
        dist = "uniform" if routing == "missing" else routing
        ids[:valid] = make_ids(dist, valid, e, k, 17).to(device)
    if routing == "missing":
        ids[:valid:2, 0] = -1
        ids[: min(valid, 16)] = -1
    weights = torch.full(ids.shape, 1 / k, dtype=torch.float32, device=device)
    out = engine.forward_routed(0, x, ids, weights, count)
    check_experts(out, x, ids, weights, block, valid)
    replay = engine.forward_routed(0, x, ids, weights, count)
    assert torch.equal(out.view(torch.uint8), replay.view(torch.uint8))


def test_multichain(build_engine, device):
    engine, block = build_engine(
        "qwen3", True, buckets=(64,), overrides={"capabilities.variant_budget": 3}
    )
    x, count = inputs(block, 64, device, True)
    check_internal(engine.forward(0, x, count), x, block, 64)


def test_no_arrivals(device):
    spec = replace(
        SPECS["synthetic"],
        routing=jq.Routing(jq.RoutingMode.external, 4),
        buckets=(64,),
    )
    block = jq.JqMoEBlock.random(spec, device, seed=19)
    engine = jq.Engine(jq.compile(spec, device=device.index), device.index)
    engine.set_layer(0, weights_from_block(block, engine.artifact.manifest))
    x, count = inputs(block, 33, device)
    ids = torch.full((len(x), spec.routing.top_k), -1, dtype=torch.int32, device=device)
    ids[16:32, 0] = 0
    weights = torch.ones_like(ids, dtype=torch.float32)
    out = engine.forward_routed(0, x, ids, weights, count)
    check_experts(out, x, ids, weights, block, 33)


def test_debug(build_engine, device):
    engine, block = build_engine("synthetic", debug=True)
    x, count = inputs(block, 7, device)
    result = engine.forward(0, x, count)
    engine.synchronize()
    workers = jq._C.read_debug(engine._handle, snapshot_only=True)["workers"]
    assert len(workers) == engine.artifact.manifest["kernels"][0]["workers"]
    for row in workers:
        assert row["issued"] == row["completed"] and row["free_units"]
        assert not row["frames"] and not row["incoming"]
        assert all(start >= end for start, end, _, _ in row["ranges"])
    check_internal(result, x, block, 7)


def test_opening_timestamps(build_engine, device):
    engine, block = build_engine("synthetic")
    x, count = inputs(block, 7, device)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    times = torch.zeros((sms, 9), dtype=torch.int64, device=device)
    expected = engine.forward(0, x, count)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = engine.observe(0, x, count, times)
    graph.replay()
    assert torch.equal(output[0], expected[0])
    assert (times[:, 0] > 0).all()
    assert (times[:, 1:5] >= times[:, :4]).all()
    assert (times[:, 8] >= times[:, 4]).all()
    work = times[times[:, 7] > 0]
    assert len(work) > 0
    assert (work[:, 5:7] >= work[:, 4:5]).all()
    assert (work[:, 5:7] <= work[:, 7:8]).all()
    assert (work[:, 5] <= work[:, 6]).all()
    assert (work[:, 7] <= work[:, 8]).all()
    first = times.clone()
    graph.replay()
    assert (times[:, 0] > first[:, 8]).all()


def test_direct_dispatch(build_engine, device):
    engine, block = build_engine("shared_ext", schedule={"compile": {"dispatch": "direct"}})
    x, count = inputs(block, 33, device)
    ids = torch.full((33, block.spec.routing.top_k), -1, dtype=torch.int32, device=device)
    weights = torch.zeros_like(ids, dtype=torch.float32)
    # More grouped rows than capacity for one expert. The other expert
    # would alias this list if its stride were measured in tokens.
    ids[:, :] = 0
    ids[::2, -1] = 1
    ids[1::4, -1] = -1
    weights.fill_(0.125)
    weights[:, 0], weights[:, 1] = 0.0625, 0.3125
    for valid in (33, 1, 0, 17):
        count.fill_(valid)
        out = engine.forward_routed(0, x, ids, weights, count)
        if valid:
            check_experts(out, x, ids, weights, block, valid)
        else:
            assert torch.count_nonzero(out) == 0
    runtime = engine.runtime_schedule()
    runtime["ablation"]["migrate"] = True
    with pytest.raises(jq.CompileError, match="compile.dispatch=direct"):
        engine.set_runtime_schedule(runtime)
