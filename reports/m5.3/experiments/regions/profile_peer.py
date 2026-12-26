"""Profile single-layer warm graph nodes using the same tuned method as admission."""

import json
import os
from importlib.metadata import version
from pathlib import Path

import torch
from compare.baselines.frameworks import prepare
from compare.workloads import SPECS
from jqbench import env


def one(w, route, n):
    path = Path(os.environ["JQ_CACHE"]) / w / "919"
    state = torch.load(path / "layer0.pt", map_location="cuda", weights_only=True)
    data = torch.load(path / f"{n}_{route}.pt", map_location="cuda", weights_only=True)
    routing = json.loads(SPECS[w].read_text())["routing"]
    meta = dict(w=w, r=route, b=n, N=state["jq_w2"].size(-1))
    call, _ = prepare(
        "sglang-triton", data["x"], data.get("ids"), data.get("weights"), state, routing, meta
    )
    assert meta["source"] == "tuned"
    for _ in range(5):
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    assert output[0].shape == data["x"].shape
    with torch.cuda.nvtx.range(f"peer-{w}-{route}-{n}"):
        for _ in range(10):
            graph.replay()
        torch.cuda.synchronize()
    print(meta, flush=True)
    return meta


env.require_idle(0)
stamp = env.stamp()
stamp.update(
    seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid), version=version("sglang")
)
assert stamp["version"] == "0.5.5" and not stamp["dirty"]
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    rows = [
        one(w, r, n)
        for w, r, n in [
            ("W1", "natural", 1),
            ("W1", "natural", 16),
            ("W1", "natural", 64),
            ("W4", "natural", 1024),
            ("W4", "hot:8", 1024),
            ("W5", "natural", 1024),
        ]
    ]
Path(os.environ["OUT"], "index.json").write_text(json.dumps(dict(stamp=stamp, rows=rows)))
