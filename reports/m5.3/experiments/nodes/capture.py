"""Capture production graph nodes independently of admission and plain timing."""

import json
import os
from pathlib import Path

import torch
from collect import Dataset, bindings, env, setup, tensor
from measure_core import admit


def profile(ds, m, route, b):
    engine = setup(ds, m, "L0", "prod", 1)
    data = tensor(ds.job(b, route)[0]["data"])
    call = bindings(engine, data, 1)[0][0]
    x = call()
    reference, error = admit(engine, data, x, ds, tensor(ds.state(0)))
    for _ in range(4):
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = call()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    tag = f"layer-{ds.key}-{m}"
    with torch.cuda.nvtx.range(tag):
        for _ in range(10):
            graph.replay()
        torch.cuda.synchronize()
    assert torch.equal(reference, result[0] if isinstance(result, tuple) else result)
    print(tag, b, error)
    return dict(tag=tag, w=ds.key, m=m, b=b, route=route, max_error=error)


env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
rows = []
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    for w in ("W1", "W2", "W3", "W4", "W5"):
        ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
        for m, r, b in [("external", "uniform", 4), ("internal", "natural", 16)]:
            rows.append(profile(ds, m, r, b))
            torch.cuda.empty_cache()
Path(os.environ["OUT"], "index.json").write_text(json.dumps(dict(stamp=stamp, rows=rows)))
