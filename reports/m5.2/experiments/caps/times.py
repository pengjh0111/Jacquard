"""Load complete cubins that pass all resource checks and time against the matching arm."""

import gzip
import json
import os
from pathlib import Path

import torch
from collect import ROOT, Dataset, abba, bindings, env, setup, tensor
from measure_core import admit

env.require_idle(0)
stamp = env.stamp()
assert not stamp["dirty"]
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
with gzip.open(ROOT / "caps/caps.json.gz", "rt") as f:
    archive = json.load(f)
assert archive["stamp"]["commit"] == stamp["commit"]
with (
    gzip.open(ROOT / "caps/times.jsonl.gz", "wt") as f,
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
):
    for case in archive["results"]:
        if "rejected" in case:
            continue
        name = case["name"]
        ds = Dataset("W1", Path(os.environ["JQ_CACHE"]), 919)
        jobs = [(r, b, ds.job(b, r)[0]) for r in ("uniform", "hot:8") for b in (1, 64, 256, 1024)]
        layers = max(job["layers"] for _, _, job in jobs)
        a = setup(ds, "external", "L0" if name == "pair64" else "mixed", "prod", layers)
        if name != "pair64":
            a.set_runtime_schedule({"ablation": {"mode": "stream"}})
        other = setup(ds, "external", name, "prod", layers)
        for r, b, job in jobs:
            data = tensor(job["data"])
            x = bindings(a, data, job["layers"])[0]
            y = bindings(other, data, job["layers"])[0]
            ref, err = admit(other, data, y[0](), ds, tensor(ds.state(0)))
            assert torch.equal(ref, y[0]())
            equal = torch.equal(ref, x[0]())
            if name != "pair64":
                assert equal
            runs = abba(x, y)
            print(name, r, b, runs[-1]["A"][1] / runs[-1]["B"][1])
            print(
                json.dumps(
                    dict(
                        stamp=stamp,
                        name=name,
                        route=r,
                        b=b,
                        layers=job["layers"],
                        max_abs=err,
                        equal=equal,
                        runs=runs,
                    )
                ),
                file=f,
                flush=True,
            )
        del a, other, x, y
        torch.cuda.empty_cache()
