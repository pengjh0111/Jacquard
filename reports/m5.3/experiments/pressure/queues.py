"""Separate full-window, empty, lock and eligibility failures in diagnostic cubins."""

import gzip
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from collect import Dataset, bindings, clock, env, setup, tensor, time_calls
from jacquard import driver

from build import ROOT, load, path


def build(job):
    w, m, arm = job
    src = path(w, m, arm, "time")
    dest = path(w, m, arm, "reasons")
    if (dest / "OK").exists():
        return
    shutil.copytree(src, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK"))

    def patch(name, changes):
        head = Path("jq") / name
        code = (driver.package_dir() / "include" / head).read_text()
        for old, new in changes:
            assert code.count(old) == 1, old
            code = code.replace(old, new)
        output = dest / "include" / head
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text('#include "jq/common/timing.cuh"\n' + code)

    patch(
        "l1/ready.cuh",
        [
            (
                "if (!tryLock())\n      return false;\n    bool found",
                """if (!tryLock()) { timing::mark(101); return false; }
    auto queued=count;
    bool found""",
            ),
            (
                "unlock();\n    return found;",
                "unlock(); timing::mark(found?100:!queued?102:queued>scan?103:104);\n"
                "    return found;",
            ),
        ],
    )
    patch(
        "l2/ctrl/worker.cuh",
        [
            (
                "return (mask & capability(kind)) &&",
                "if (!(mask & capability(kind))) {timing::mark(120+unsigned(kind));return false;} "
                "timing::mark(110+unsigned(kind)); return",
            )
        ],
    )
    patch(
        "l2/ctrl/dispatch.cuh",
        [
            (
                "if (tail - head == Capacity || tail - retired == tickets ||",
                "timing::mark(tail-head==Capacity?105:tail-retired==tickets?106:107);\n"
                "    if (tail - head == Capacity || tail - retired == tickets ||",
            ),
            ("if (!w)\n      return false;", "if (!w) {timing::mark(108);return false;}"),
            ("if (!reserved) {", "if (!reserved) { if constexpr (Direct) timing::mark(109);"),
        ],
    )
    manifest = load(src).manifest
    cmd = driver._toolchain(manifest["target"]["nvcc_arch"], ["-DJQ_KERNEL_TIMING"])
    cmd.insert(1, "-I" + str(dest / "include"))
    log = driver._run([*cmd, "-o", str(dest / "kernel.cubin"), str(dest / "kernel.cu")])
    driver._resources(manifest, log)
    (dest / "manifest.json").write_text(json.dumps(manifest))
    (dest / "OK").touch()


def run(job):
    w, m, arm = job
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    prod, probe = (setup(ds, m, arm, k, 1) for k in ["prod", "reasons"])
    for b in (1, 16, 64, 1024):
        data = tensor(ds.job(b, "natural")[0]["data"])
        calls, _, args = bindings(prod, data, 1)
        timed, read = clock(probe, args)
        x = calls[0]()
        base = time_calls(calls)["median"]
        observed = time_calls([timed])["median"]
        y, _, events = read()
        assert all(torch.equal(i, j) for i, j in zip(x, y, strict=True))
        counts = np.bincount(events[:, 2], minlength=128)
        assert sum(counts[100:105]) == sum(counts[114:118]) and counts[53] > 0
        print(job, b, counts[53], counts[100:110])
        yield dict(
            stamp=stamp,
            w=w,
            b=b,
            r="natural",
            arm=arm,
            counts=counts.tolist(),
            max_records=int(np.bincount(events[:, 0]).max()),
            base=base,
            probe=observed,
            resources=probe.artifact.manifest["kernels"][0]["resources"],
        )
        del timed, read


jobs = [(w, "internal", a) for w in ("W1", "W4", "W5") for a in ("F1", "F2")]
with ThreadPoolExecutor(6) as pool:
    list(pool.map(build, jobs))
env.require_idle(0)
stamp = env.stamp()
assert not stamp["dirty"]
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
with (
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
    gzip.open(ROOT / "pressure.jsonl.gz", "wt") as f,
):
    for job in jobs:
        for row in run(job):
            print(json.dumps(row), file=f, flush=True)
        torch.cuda.empty_cache()
