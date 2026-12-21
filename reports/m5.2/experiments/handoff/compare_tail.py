"""Alternate two ABI-compatible production cubins in the same process."""

import gzip
import json
import os
from pathlib import Path

import jacquard as jq
import torch
from collect import ROOT, Dataset, abba, bindings, env, tensor
from compare.run import clocks
from measure_core import admit

from build import load

old = Path(os.environ["PREVIOUS"])


def compare(w, mode, inputs, stamp):
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    jobs = [ds.job(r["b"], r["route"])[0] for r in inputs]
    count = max(j["layers"] for j in jobs)
    artifacts = [load(d / "art" / w / mode / "L0" / "prod") for d in (old, ROOT)]
    assert artifacts[0].schedule == artifacts[1].schedule
    engines = [jq.Engine(a, num_layers=count) for a in artifacts]
    for i in range(count):
        state = tensor(ds.state(i))
        for engine in engines:
            engine.set_layer(
                i, {v["name"]: state[v["param"]] for v in engine.artifact.manifest["weights"]}
            )
    for row, job in zip(inputs, jobs, strict=True):
        data = tensor(job["data"])
        a, b = [bindings(e, data, job["layers"])[0] for e in engines]
        for i, (left, right) in enumerate(zip(a, b, strict=True)):
            before = left()
            if i == 0:
                admit(engines[0], data, before, ds, tensor(ds.state(0)))
            after = right()
            if mode == "external":
                assert torch.equal(before, after)
            else:
                assert all(torch.equal(x, y) for x, y in zip(before, after, strict=True))
        prior = clocks()
        runs = abba(a, b)
        result = dict(
            stamp=stamp,
            previous=row["stamp"]["commit"],
            w=w,
            b=row["b"],
            route=row["route"],
            layers=job["layers"],
            before=prior,
            after=clocks(),
            runs=runs,
        )
        print(w, row["route"], row["b"], runs[-1]["A"][1] / runs[-1]["B"][1], flush=True)
        yield result


env.require_idle(0)
stamp = env.stamp()
assert not stamp["dirty"]
stamp.update(uuid=str(torch.cuda.get_device_properties(0).uuid), seed=919)
with gzip.open(old / "core.jsonl.gz", "rt") as f:
    points = list(map(json.loads, f))
with (
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
    gzip.open(ROOT / "paired.jsonl.gz", "wt") as f,
):
    for w in ("W1", "W5", "W4", "W2"):
        for mode in ("internal", "external"):
            inputs = [
                r
                for r in points
                if r["w"] == w and (mode == "internal") == (r["route"] == "natural")
            ]
            for row in compare(w, mode, inputs, stamp):
                print(json.dumps(row), file=f)
            torch.cuda.empty_cache()
