"""Feed the exact natural selections to the external entry and replay interval edges."""

import gzip
import json
import os
from functools import partial
from pathlib import Path

import torch
from collect import ROOT, Dataset, abba, bindings, env, setup, tensor
from compare.run import clocks
from main_table import batches
from measure_core import admit


def compare(ds):
    jobs = [ds.job(b, "natural")[0] for b in batches]
    count = max(x["layers"] for x in jobs)
    inside, outside = [setup(ds, m, "L0", "prod", count) for m in ("internal", "external")]
    for b, job in zip(batches, jobs, strict=True):
        data = tensor(job["data"])
        calls, _, args = bindings(inside, data, job["layers"])
        expert = []
        errors = []
        for i, call in enumerate(calls):
            raw = call()
            a, ids, weights = raw
            state = tensor(ds.state(i))
            _, e = admit(inside, data, raw, ds, state)
            ext = partial(outside.forward_routed, i, topk_ids=ids, topk_weights=weights, **args)
            y = ext()
            _, f = admit(outside, dict(x=data["x"], ids=ids, weights=weights), y, ds, state)
            errors.append([e, f, torch.equal(a, y), float((a.float() - y.float()).abs().max())])
            assert torch.equal(y, ext())
            expert.append(ext)
            del state
        before = clocks()
        runs = abba(calls, expert)
        print(ds.key, b, errors, flush=True)
        yield dict(
            stamp=stamp, w=ds.key, b=b, errors=errors, before=before, after=clocks(), runs=runs
        )
    x = tensor(jobs[-1]["data"])["x"]
    state = tensor(ds.state(0))
    table = inside.artifact.schedule["compile"]["route"]
    edges = {0, 1, len(x)}
    for a in table:
        edges.update(i for i in range(a["end"] - 1, a["end"] + 2) if 0 <= i <= len(x))
    count_dev = torch.tensor([len(x)], dtype=torch.int32, device="cuda")
    inside.forward(0, x, count_dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        fixed = inside.forward(0, x, count_dev)
    for n in sorted(edges):
        count_dev.fill_(n)
        graph.replay()
        y, ids, weights = fixed
        assert (
            not y[n:].count_nonzero() and (ids[n:] == -1).all() and not weights[n:].count_nonzero()
        )
        choice = next(a for a in table if n <= a["end"])
        error = 0.0
        if n:
            _, error = admit(inside, dict(x=x[:n]), (y[:n], ids[:n], weights[:n]), ds, state)
        compact = inside.forward(0, x[:n], count_dev)
        assert all(torch.equal(a[:n], b) for a, b in zip(fixed, compact, strict=True)), (
            ds.key,
            n,
            choice,
        )
        yield dict(
            stamp=stamp, w=ds.key, b=n, padded=len(x), choice=choice, error=error, equal=True
        )


env.require_idle(0)
stamp = env.stamp()
assert not stamp["dirty"]
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
with (
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
    gzip.open(ROOT / "boundaries.jsonl.gz", "wt") as f,
):
    for w in ("W1", "W2", "W3", "W4", "W5"):
        for obs in compare(Dataset(w, Path(os.environ["JQ_CACHE"]), 919)):
            print(json.dumps(obs), file=f, flush=True)
        torch.cuda.empty_cache()
