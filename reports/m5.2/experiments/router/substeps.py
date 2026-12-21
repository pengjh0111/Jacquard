"""Separate routing work, split loads, selection, append and synchronization at valid B."""

import gzip
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import jacquard.driver as driver
import numpy as np
import torch
from collect import Dataset, bindings, clock, env, setup, tensor, time_calls
from measure_core import admit

from build import ROOT, load, path


def build(job):
    w, layout = job
    base = path(w, "internal", layout)
    target = path(w, "internal", layout, "substeps")
    if (target / "OK").exists():
        return
    assert (base / "OK").exists()
    shutil.copytree(base, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK"))
    shutil.copytree("lib", target / "lib", dirs_exist_ok=True)

    def add(file, start, before):
        p = target / "lib/jq/l2" / file
        txt = p.read_text()
        assert txt.count(start) == 1
        p.write_text(
            '#include "jq/common/timing.cuh"\n' + txt.replace(start, before + "\n" + start)
        )

    add("ctrl/opening.cuh", "    auto plan = C::route(valid);", "    timing::mark(120);")
    add("route/topk_select.cuh", "      if (t < valid)", "      timing::mark(121,t);")
    add("route/topk_select.cuh", "    lists.publish();", "    timing::mark(122,first);")
    add("ctrl/opening.cuh", "    stamp(p, 3);", "    timing::mark(123);")
    manifest = load(base).manifest
    cmd = driver._toolchain(manifest["target"]["nvcc_arch"], ["-DJQ_KERNEL_TIMING"])
    cmd.insert(1, "-I" + str(target / "lib"))
    log = driver._run([*cmd, "-o", str(target / "kernel.cubin"), str(target / "kernel.cu")])
    driver._resources(manifest, log)
    (target / "manifest.json").write_text(json.dumps(manifest))
    (target / "OK").touch()


def summarize(t, a, warps, b):
    def event(k):
        return a[a[:, 2] == k]

    def times(k):
        return event(k)[:, 1]

    def stats(values):
        assert len(values) > 0 and min(values) >= 0
        return np.percentile(values, [10, 50, 90, 100]).tolist()

    assert all(
        np.array_equal(event(k)[:, [0, 3]], event(24)[:, [0, 3]]) for k in (25, 121, 122, 26)
    )
    assert sorted(event(24)[:, 3].tolist()) == list(range(b))
    return dict(
        body=stats(times(20) - times(120)[::warps]),
        logits_barrier=stats(times(21) - times(20)),
        split=stats(times(25) - times(24)),
        topk=stats(times(121) - times(25)),
        append=stats(times(122) - times(121)),
        publish=stats(times(26) - times(122)),
        select_barrier=stats(times(123) - times(22)),
        ready_logits=stats(t[:, 2] - t[:, 1]),
        ready_counts=stats(t[:, 3] - t[:, 1]),
        entries=len(a),
        busy_warps=len(np.unique(event(24)[:, 0])),
    )


def measure(w, layout):
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    p = setup(ds, "internal", layout, "prod", 1)
    probe = setup(ds, "internal", layout, "substeps", 1)
    k = probe.artifact.manifest["kernels"][0]
    state = tensor(ds.state(0))
    for b in (1, 4, 16, 64, 256, 1024):
        data = tensor(ds.job(b, "natural")[0]["data"])
        calls, _, args = bindings(p, data, 1)
        call, read = clock(probe, args)
        raw = calls[0]()
        _, error = admit(p, data, raw, ds, state)
        plain = time_calls(calls)["median"]
        observed = time_calls([call])["median"]
        samples = []
        for _ in range(3):
            result, stamps, a = read()
            assert all(torch.equal(x, y) for x, y in zip(raw, result, strict=True))
            samples.append(summarize(stamps, a, k["threads"] // 32, b))
        route = next(v for v in p.artifact.schedule["compile"]["route"] if v["end"] >= b)
        print(w, b, layout, route, plain, observed)
        yield dict(
            stamp=stamp,
            w=w,
            b=b,
            layout=layout,
            route=route,
            max_abs=error,
            plain=plain,
            observed=observed,
            samples=samples,
            resources=k["resources"],
        )
        del call, read


jobs = list(
    product(
        ("W1", "W2", "W5"), ["L0"] + [f + str(s) for f in ("gemv", "mma") for s in (1, 2, 4, 8)]
    )
)
with ThreadPoolExecutor(5) as team:
    list(team.map(build, jobs))
env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
with (
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
    gzip.open(ROOT / "substeps.jsonl.gz", "wt") as f,
):
    for job in jobs:
        for r in measure(*job):
            print(json.dumps(r), file=f, flush=True)
        torch.cuda.empty_cache()
