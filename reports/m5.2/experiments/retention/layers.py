"""Measure the loaded and packed 48-layer expert weights in a single domain."""

import json
from time import perf_counter

import jacquard as jq
import torch
from checks import assert_close_to_reference
from collect import env
from jacquard import reference

from build import ROOT, load, path


def run(stamp):
    art = load(path("W1", "external", "L0"))
    layer = art.manifest["layer"]
    weights = art.manifest["weights"]
    layers = 48
    free = torch.cuda.mem_get_info()[0]
    gen = torch.Generator(device="cuda").manual_seed(stamp["seed"])
    k = layer["top_k"]
    x = torch.randn((1, layer["hidden"]), device="cuda", dtype=torch.bfloat16, generator=gen)
    ids = torch.arange(k, device="cuda", dtype=torch.int32).view(1, k)
    scores = torch.full((1, k), 1 / k, device="cuda")
    valid = torch.ones((1,), device="cuda", dtype=torch.int32)
    args = dict(hidden=x, topk_ids=ids, topk_weights=scores, valid_tokens=valid)
    start = torch.cuda.memory_allocated()
    original = [
        {
            entry["name"]: torch.empty(
                entry["shape"], device="cuda", dtype=torch.bfloat16
            ).uniform_(-0.02, 0.02, generator=gen)
            for entry in weights
        }
        for _ in range(layers)
    ]
    torch.cuda.synchronize()
    loaded = torch.cuda.memory_allocated()
    engine = jq.Engine(art, num_layers=layers)
    torch.cuda.synchronize()
    ready = torch.cuda.memory_allocated()
    records = []
    for i, source in enumerate(original):
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        t = perf_counter()
        engine.set_layer(i, source)
        torch.cuda.synchronize()
        elapsed = perf_counter() - t
        source.pop("w13")
        records.append(
            dict(
                slot=i,
                seconds=elapsed,
                peak=torch.cuda.max_memory_allocated() - before,
                change=torch.cuda.memory_allocated() - before,
                live=torch.cuda.memory_allocated(),
            )
        )
    packed = torch.cuda.memory_allocated()
    # Reconstruct each logical matrix by resetting the original random sequence.
    gen.manual_seed(stamp["seed"])
    torch.randn(x.shape, device="cuda", dtype=x.dtype, generator=gen)
    for i, source in enumerate(original):
        logical = {
            entry["name"]: torch.empty(
                entry["shape"], device="cuda", dtype=torch.bfloat16
            ).uniform_(-0.02, 0.02, generator=gen)
            for entry in weights
        }
        assert torch.equal(source["w2"], logical["w2"])
        ref = reference.moe_experts(x, ids, scores, logical["w13"], source["w2"])
        out = engine.forward_routed(i, **args)
        assert_close_to_reference(out, ref, jq.DType.bf16)
        records[i]["error"] = float((ref.float() - out.float()).abs().max())
        del logical, ref, out
    eager = [engine.forward_routed(i, **args) for i in range(layers)]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        replay = [engine.forward_routed(i, **args) for i in range(layers)]
    for _ in range(5):
        graph.replay()
    assert all(torch.equal(r, e) for r, e in zip(replay, eager, strict=True))
    samples = []
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(50):
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b))
    return dict(
        stamp=stamp,
        free=free,
        original=loaded - start,
        engine=ready - loaded,
        retained=packed - ready,
        workspace=art.manifest["workspace"]["bytes"],
        layers=records,
        rotation_ms=samples,
    )


env.require_idle(0)
stamp = env.stamp()
assert not stamp["dirty"]
stamp.update(seed=8823, uuid=str(torch.cuda.get_device_properties(0).uuid))
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    result = run(stamp)
    print(result["original"], result["retained"], max(x["peak"] for x in result["layers"]))
    (ROOT / "retention.json").write_text(json.dumps(result, indent=2) + "\n")
