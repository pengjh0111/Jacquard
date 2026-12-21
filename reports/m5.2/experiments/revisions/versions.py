"""Alternate two ABI-compatible production cubins in the same process."""

import gzip
import json
import os
from pathlib import Path

import jacquard as jq
import torch
from collect import ROOT, Dataset, abba, bindings, env, tensor
from compare.run import clocks
from main_table import batches, dists
from measure_core import admit

from build import load

old = Path(os.environ["PREVIOUS"])


def compare(w, mode, inputs, stamp):
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    jobs = [ds.job(r["b"], r["route"])[0] for r in inputs]
    count = max(j["layers"] for j in jobs)
    artifacts = [load(d / "art" / w / mode / "L0" / "prod") for d in (old, ROOT)]
    assert [a.schedule["schema"] for a in artifacts] == [3, 4]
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
        errors = [0.0, 0.0]
        for i, (left, right) in enumerate(zip(a, b, strict=True)):
            before = left()
            after = right()
            state = tensor(ds.state(i))
            for j, value in enumerate((before, after)):
                _, error = admit(engines[j], data, value, ds, state)
                errors[j] = max(errors[j], error)
                again = (left, right)[j]()
                if mode == "external":
                    assert torch.equal(value, again)
                else:
                    assert all(torch.equal(x, y) for x, y in zip(value, again, strict=True))
        prior = clocks()
        runs = abba(a, b)
        result = dict(
            stamp=stamp,
            previous=previous,
            errors=errors,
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
    reference = json.loads(next(f))["stamp"]
    assert not reference["dirty"] and reference["uuid"] == stamp["uuid"]
    previous = reference["commit"]
    assert previous.startswith("76c16aa")
points = [
    dict(w=w, route=r, b=b) for w in ("W1", "W2", "W3", "W4", "W5") for r in dists for b in batches
]
with (
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
    gzip.open(ROOT / "revisions.jsonl.gz", "wt") as f,
):
    for w in ("W1", "W2", "W3", "W4", "W5"):
        for mode in ("internal", "external"):
            inputs = [
                r
                for r in points
                if r["w"] == w and (mode == "internal") == (r["route"] == "natural")
            ]
            for row in compare(w, mode, inputs, stamp):
                print(json.dumps(row), file=f)
            torch.cuda.empty_cache()
