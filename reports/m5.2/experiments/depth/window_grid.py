"""Constrain runtime strategy and vary D, P, and preissue with identical cuts."""

import gzip
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from collect import ROOT, Dataset, abba, bindings, env, setup, tensor
from compare.run import clocks
from measure_core import admit

import build

expanded = bool(os.getenv("JQ_EXPANDED_P"))
cases = [(d, p) for d in (2, 3, 4) for p in range(d) if not expanded or p in (0, 3)]


def window(w, m, name):
    s = build.load(build.path(w, m, "L0")).schedule
    depth, p = map(int, name[1:])
    c = s["compile"]
    assert c["pool"]["page_k"] == [64, 64] and c["fragments"]["capacity"] == 2
    c["pool"]["window"] = depth
    for mode in c["modes"]:
        mode.update(
            mma_inflight=p,
            slots=2 * depth,
            activation_bytes=2 * depth * 8192,
            reserved_slots=depth,
            reserved_activation=depth,
            resident_bytes=1024,
        )
    for entry in s["runtime"]["tables"]["strategy"]:
        assert entry["kind"] == "packed"
        entry["resident_width"] = 0
    return s


def trial(w, d, p):
    layout = f"d{d}{p}"
    path = build.path(w, "external", layout)
    if not (path / "OK").exists():
        yield dict(stamp=stamp, w=w, layout=layout, error=(path / "error").read_text()[-2500:])
        return
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    jobs = [(b, r, ds.job(b, r)[0]) for b in (1, 16, 256, 1024) for r in ("uniform", "zipf:1.2")]
    n = max(x["layers"] for _, _, x in jobs)
    a, c = [setup(ds, "external", k, "prod", n) for k in ("L0", layout)]
    manifest = c.artifact.manifest["kernels"][0]
    for b, r, job in jobs:
        data = tensor(job["data"])
        A = bindings(a, data, job["layers"])[0]
        B = bindings(c, data, job["layers"])[0]
        expected = [f() for f in A]
        _, error = admit(a, data, expected[0], ds, tensor(ds.state(0)))
        for lead in range(d + 1):
            c.set_runtime_schedule({"pool": {"preissue": {"depth": lead}}})
            assert all(torch.equal(f(), y) for f, y in zip(B, expected, strict=True))
            before = clocks()
            runs = abba(A, B)
            print(w, d, p, b, r, lead, runs[-1]["A"][1] / runs[-1]["B"][1])
            yield dict(
                stamp=stamp,
                w=w,
                layout=layout,
                b=b,
                route=r,
                lead=lead,
                d=d,
                p=p,
                before=before,
                after=clocks(),
                layers=len(A),
                max_abs=error,
                runs=runs,
                resources=manifest["resources"],
                smem=manifest["smem_bytes"],
            )


if expanded:
    from functools import partial

    build.jq.compile = partial(build.jq.compile, calibration=str(ROOT / "step.json"))
build.schedule = window
export = build.driver.export


def serial(*args, **kwargs):
    with build.lock:
        return export(*args, **kwargs)


build.driver.export = serial
jobs = [(w, d, p) for w in ("W1", "W5") for d, p in cases]
with ThreadPoolExecutor(6) as team:
    list(team.map(build.build, [(w, "external", f"d{d}{p}", "prod") for w, d, p in jobs]))
env.require_idle(0)
stamp = env.stamp()
assert not stamp["dirty"]
stamp.update(
    uuid=str(torch.cuda.get_device_properties(0).uuid),
    seed=919,
    patch="experiments/depth/windows.patch",
)
with (
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
    gzip.open(ROOT / ("expanded.jsonl.gz" if expanded else "windows.jsonl.gz"), "wt") as f,
):
    for j in jobs:
        for row in trial(*j):
            print(json.dumps(row), file=f, flush=True)
        torch.cuda.empty_cache()
