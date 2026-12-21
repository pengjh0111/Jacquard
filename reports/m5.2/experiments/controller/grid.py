"""Separate additional worker capacity from the benefit of moving leases."""

import gzip
import json
import os
from pathlib import Path

import torch
from collect import ROOT, Dataset, abba, bindings, env, setup, tensor
from compare.run import clocks
from measure_core import admit

import build


def config(w, m, name):
    return dict(compile=dict(controllers=0), runtime=dict(phi=0, ablation=dict(migrate=False)))


def compare(w, m):
    path = build.path(w, m, "extra_worker")
    if not (path / "OK").exists():
        yield dict(stamp=stamp, w=w, mode=m, error=(path / "error").read_text()[-2000:])
        return
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    jobs = [
        (r, b, ds.job(b, r)[0])
        for b in (1, 4, 16, 64, 256, 1024)
        for r in ("natural", "uniform", "zipf:1.2", "hot:8")
        if (r == "natural") == (m == "internal")
        and (w != "W4" or (b in (1, 64, 1024) and r in ("natural", "hot:8")))
    ]
    engines = [
        setup(ds, m, n, "prod", max(j["layers"] for _, _, j in jobs))
        for n in ("L0", "extra_worker")
    ]
    engines[0].set_runtime_schedule(dict(phi=0, ablation=dict(migrate=False)))
    for r, b, job in jobs:
        data = tensor(job["data"])
        samples = []
        plans = []
        outputs = []
        for e in engines:
            calls, _, args = bindings(e, data, job["layers"])
            samples.append(calls)
            out, error = admit(e, data, calls[0](), ds, tensor(ds.state(0)))
            outputs.append(out)
            plan = e.dump_plan(b, args)
            assert not plan["migrations"] and all(
                lease["issues"] == 1 and lease["end_ns"] >= lease["issue_ns"]
                for lease in plan["leases"]
            )
            plans.append(
                dict(
                    workers=plan["workers"],
                    leases=len(plan["leases"]),
                    max_abs=error,
                    parts=max(lease["first_parts"] for lease in plan["leases"]),
                    schedule=e.artifact.schedule,
                    kernel=e.artifact.manifest["kernels"][0],
                )
            )
        before = clocks()
        runs = abba(*samples)
        print(w, r, b, runs[-1]["A"][1] / runs[-1]["B"][1])
        yield dict(
            stamp=stamp,
            w=w,
            b=b,
            route=r,
            layers=len(samples[0]),
            plans=plans,
            equal=torch.equal(*outputs),
            runs=runs,
            before=before,
            after=clocks(),
        )


env.require_idle(0)
stamp = env.stamp()
stamp.update(uuid=str(torch.cuda.get_device_properties(0).uuid), seed=919)
assert not stamp["dirty"]
build.schedule = config
jobs = [
    (w, m, "extra_worker", "prod") for w in ("W1", "W5", "W4") for m in ("internal", "external")
]
for job in jobs:
    build.build(job)
with (
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
    gzip.open(ROOT / "extra_worker.jsonl.gz", "wt") as f,
):
    for w, m, *_ in jobs:
        for x in compare(w, m):
            print(json.dumps(x), file=f, flush=True)
        torch.cuda.empty_cache()
