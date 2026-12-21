"""Bound timer records per chain for the hot-expert experiments."""

import gzip
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jacquard.driver as driver
import numpy as np
import torch
from collect import Dataset, bindings, clock, env, setup, tensor, time_calls
from measure_core import admit
from sweep import jobs

from build import ROOT, load, path


def insert(code, before, add):
    assert code.count(before) == 1, before
    return code.replace(before, add + "\n" + before)


def build(job):
    w, m, layout = job
    base = path(w, m, layout)
    dest = path(w, m, layout, "wait")
    if (dest / "OK").exists():
        return
    shutil.copytree(base, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK"))
    if layout != "tokenpair":
        shutil.copytree("lib", dest / "lib", dirs_exist_ok=True)
    header = dest / "lib/jq/l2/mma/fragment.cuh"
    code = '#include "jq/common/timing.cuh"\n' + header.read_text()
    code = insert(
        code,
        "    math.zero();",
        """
    auto now=[]() { return unsigned(l0::globaltimer_ns()); };
    unsigned fullNs=0,firstNs=0,mmaNs=0,waitNs=0,releaseNs=0;
    """,
    )
    code = insert(code, "      unsigned start;", "      unsigned a0=now();")
    code = insert(
        code,
        "      auto *w = address(i);",
        """
      unsigned a1=now();
      fullNs+=a1-a0;
      if (!i) firstNs=a1-a0;""",
    )
    code = insert(code, "      l0::wgmma_wait<Inflight>();", "      unsigned a2=now();")
    code = insert(code, "      if (i >= Inflight) {", "      unsigned a3=now();")
    code = insert(
        code,
        "    }\n    l0::wgmma_wait<0>();",
        """
      unsigned a4=now();
      mmaNs+=a2-a1;
      waitNs+=a3-a2;
      releaseNs+=a4-a3;""",
    )
    code = insert(code, "    l0::wgmma_wait<0>();", "    unsigned drain=now();")
    code = insert(
        code,
        "  }\n};\n} // namespace jq::l2::mma",
        """
    drain=now()-drain;
    timing::mark(130,pages);
    timing::mark(131,fullNs);
    timing::mark(132,firstNs);
    timing::mark(133,mmaNs);
    timing::mark(134,waitNs);
    timing::mark(135,releaseNs);
    timing::mark(136,drain);""",
    )
    header.write_text(code)
    expert = dest / "lib/jq/l2/ctrl/expert.cuh"
    code = expert.read_text()
    target = (
        "    l0::named_bar_sync(barrier, participants);\n    if (threadIdx.x % participants == 0) {"
    )
    assert code.count(target) == 1
    expert.write_text(
        code.replace(
            target,
            """    unsigned syncStart=l0::globaltimer_ns();
    l0::named_bar_sync(barrier, participants);
    timing::mark(137,unsigned(l0::globaltimer_ns())-syncStart);
    if (threadIdx.x % participants == 0) {""",
        )
    )
    manifest = load(base).manifest
    cmd = driver._toolchain(manifest["target"]["nvcc_arch"], ["-DJQ_KERNEL_TIMING"])
    cmd.insert(1, "-I" + str(dest / "lib"))
    log = driver._run([*cmd, "-o", str(dest / "kernel.cubin"), str(dest / "kernel.cu")])
    driver._resources(manifest, log)
    (dest / "manifest.json").write_text(json.dumps(manifest))
    (dest / "OK").touch()


def reduce(a):
    events = [a[a[:, 2] == k] for k in range(130, 138)]
    assert all(np.array_equal(e[:, 0], events[0][:, 0]) for e in events)
    n = events[0][:, 3]
    assert (n > 0).all()
    result = dict(records=len(a), warps=len(n), pages=int(n.sum()))
    for field, e in zip(
        ("full", "first", "mma", "wait", "release", "drain", "barrier"), events[1:], strict=True
    ):
        total = e[:, 3]
        assert min(total) >= 0
        per = total / n if field in ("full", "mma", "wait", "release") else total
        result[field] = dict(
            total_ns=int(total.sum()), pct=np.percentile(per, [10, 50, 90, 100]).tolist()
        )
    return result


def measure(w, m, layout):
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    p, t = [setup(ds, m, layout, k, 1) for k in ("prod", "wait")]
    state = tensor(ds.state(0))
    for x, y, z, b, r, _ in jobs():
        if (x, y, z) != (w, m, layout):
            continue
        data = tensor(ds.job(b, r)[0]["data"])
        calls, _, args = bindings(p, data, 1)
        raw = calls[0]()
        _, error = admit(p, data, raw, ds, state)
        call, read = clock(t, args)
        plain = time_calls(calls)["median"]
        observed = time_calls([call])["median"]
        samples = []
        for _ in range(3):
            result, _, a = read()
            if m == "internal":
                assert all(torch.equal(i, j) for i, j in zip(result, raw, strict=True))
            else:
                assert torch.equal(result[0], raw)
            samples.append(reduce(a))
        print(w, m, layout, r, b, plain, observed)
        yield dict(
            stamp=stamp,
            w=w,
            b=b,
            route=r,
            layout=layout,
            max_abs=error,
            plain=plain,
            observed=observed,
            samples=samples,
            resources=t.artifact.manifest["kernels"][0]["resources"],
        )
        del call, read


os.environ["JQ_TILES_ONLY"] = "L0,pairwide,tokenpair"
variants = sorted({(w, m, k) for w, m, k, *_ in jobs()})
with ThreadPoolExecutor(5) as team:
    list(team.map(build, variants))
env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
with (
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
    gzip.open(ROOT / "page_wait.jsonl.gz", "wt") as out,
):
    for job in variants:
        for row in measure(*job):
            print(json.dumps(row), file=out, flush=True)
        torch.cuda.empty_cache()
