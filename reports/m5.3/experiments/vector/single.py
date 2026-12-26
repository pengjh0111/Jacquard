"""Test the one-live-row dot product in both complete fixed dispatch paths."""

import json
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from collect import ROOT, Dataset, abba, bindings, env, setup, tensor
from compare.run import clocks
from jacquard import driver
from jacquard.tools.plancheck import check
from measure_core import admit

import build


def compile_one(key):
    w, m, arm = key
    src = build.path(w, m, arm)
    dest = build.path(w, m, arm + "-dot")
    if (dest / "OK").exists():
        return
    shutil.copytree(src, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK"))
    lib = dest / "include"
    for header in ["l2/mma/fragment.cuh", "l2/ctrl/expert.cuh"]:
        h = Path("jq") / header
        text = (driver.package_dir() / "include" / h).read_text()
        if "fragment" in header:
            i = text.index("    if constexpr (Sharing == Share::activation)")
            j = text.index("\n  }", i)
            text = text[:i] + Path(__file__).with_name("step.inc").read_text() + text[j:]
        else:
            old = "    bool tail = true;"
            assert text.count(old) == 1
            text = text.replace(
                old,
                """    if (lease.count!=1) __trap();
#pragma unroll
    for(int i=0;i<S;++i) {
#pragma unroll
      for(int j=0;j<2;++j) {
        auto &v=math.acc[i][2*j];
        v+=__shfl_down_sync(0xffffffff,v,2,4);
        v+=__shfl_down_sync(0xffffffff,v,1,4);
      }
    }
    bool tail = true;""",
            )
        (lib / h).parent.mkdir(parents=True, exist_ok=True)
        (lib / h).write_text(text)
    meta = build.load(src).manifest
    cmd = driver._toolchain(meta["target"]["nvcc_arch"], [])
    cmd.insert(1, "-I" + str(lib))
    log = driver._run([*cmd, "-o", str(dest / "kernel.cubin"), str(dest / "kernel.cu")])
    assert not re.search(r"\bC75(?:07|08|09|10|15)\b", log)
    driver._resources(meta, log)
    (dest / "manifest.json").write_text(json.dumps(meta))
    (dest / "OK").touch()
    print(key, meta["kernels"][0]["resources"], flush=True)


def measure(w, m, arm):
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    routes = ["natural"] if m == "internal" else ["uniform", "hot:8", "zipf:1.2"]
    jobs = {r: ds.job(1, r)[0] for r in routes}
    n = max(job["layers"] for job in jobs.values())
    orig, dot = (setup(ds, m, k, "prod", n) for k in (arm, arm + "-dot"))
    end = orig.artifact.schedule["limits"]["max_tokens"]
    setting = dict(
        tables=dict(
            strategy=[dict(end=end, width=8, S=1, kind="packed", resident_width=8, outer_width=8)]
        )
    )
    for e in [orig, dot]:
        e.set_runtime_schedule(setting)
    for r, job in jobs.items():
        data = tensor(job["data"])
        A, _, args = bindings(orig, data, job["layers"])
        B = bindings(dot, data, job["layers"])[0]
        p = orig.dump_plan(1, args)
        check(p)
        assert all(lease["count"] == 1 and not lease["token_rows"] for lease in p["leases"])
        errors = []
        for i, (a, b) in enumerate(zip(A, B, strict=True)):
            state = tensor(ds.state(i))
            x = a()
            y = b()
            if m == "internal":
                assert all(torch.equal(u, v) for u, v in zip(x[1:], y[1:], strict=True))
            _, ea = admit(orig, data, x, ds, state)
            output, eb = admit(dot, data, y, ds, state)
            again = b()
            assert torch.equal(output, again[0] if m == "internal" else again)
            errors.append([ea, eb])
        q = dot.dump_plan(1, args)
        check(q)
        keys = "id expert owner executor projection begin end page stop count width states".split()
        assert [[lease[k] for k in keys] for lease in q["leases"]] == [
            [lease[k] for k in keys] for lease in p["leases"]
        ]
        before = clocks()
        trials = abba(A, B)
        doc = dict(
            stamp=stamp,
            w=w,
            b=1,
            r=r,
            arm=arm,
            layers=len(A),
            settings=setting,
            errors=errors,
            before=before,
            after=clocks(),
            abba=trials,
            resources=[e.artifact.manifest["kernels"][0]["resources"] for e in (orig, dot)],
        )
        (ROOT / f"dot-{w}-{arm}-{r}.json").write_text(json.dumps(doc))
        print(w, r, arm, trials[-1]["A"][1] / trials[-1]["B"][1], flush=True)


jobs = [(w, m, arm) for w in ("W1", "W5") for m in ("internal", "external") for arm in ("F1", "F2")]
with ThreadPoolExecutor(6) as pool:
    list(pool.map(compile_one, jobs))
env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    for key in jobs:
        measure(*key)
        torch.cuda.empty_cache()
