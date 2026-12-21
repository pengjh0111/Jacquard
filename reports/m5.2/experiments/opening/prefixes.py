"""Stop generated programs at successively later points. These probes give no layer output."""

import gzip
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jacquard.driver as drv
import torch
from collect import Dataset, abba, bindings, env, setup, tensor

from build import ROOT, load, path


def build(job):
    w, m, stage = job
    src = path(w, m, "L0", "prod")
    dest = path(w, m, "L0", stage)
    if (dest / "OK").exists():
        return
    shutil.copytree(src, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK"))
    code = (src / "kernel.cu").read_text()
    cut = dict(
        empty="  stamp(p,0);",
        bank="  auto &context=sm.context;",
        route="  boot.build(",
        bootstrap="  packSelected(",
        pack="  if(plan && !blockIdx.x)",
    )
    start = code.index('extern "C" __global__')
    code = code[: code.index(cut[stage], start)]
    # No shared-page TMA may still be in flight at this artificial boundary.
    code = code.replace("if(blockIdx.x<C::workers)executor.begin(log);", "")
    if stage == "empty":
        code += "  if constexpr(C::pdl)l0::wait_dependency();\n"
    else:
        if stage in ("bootstrap", "pack"):
            code += "  if(!threadIdx.x && blockIdx.x<C::workers) "
            code += (
                "static_cast<volatile unsigned*>(p.out)[blockIdx.x]=boot.forecast(blockIdx.x);\n"
            )
        code += "  events.depart(C::departure,generation,leases,C::leaseCount);\n"
    code += "  if constexpr(C::pdl)l0::launch_dependents();\n}\n} // namespace jq::generated\n"
    (dest / "kernel.cu").write_text(code)
    manifest = load(src).manifest
    cmd = drv._toolchain(manifest["target"]["nvcc_arch"], [])
    log = drv._run([*cmd, "-o", str(dest / "kernel.cubin"), str(dest / "kernel.cu")])
    drv._resources(manifest, log)
    (dest / "manifest.json").write_text(json.dumps(manifest))
    (dest / "OK").touch()


env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
stages = ("empty", "bank", "route", "bootstrap", "pack")
cases = [("W1", "internal", "natural"), ("W5", "internal", "natural"), ("W4", "external", "hot:8")]
with ThreadPoolExecutor(6) as pool:
    list(pool.map(build, [(w, m, k) for w, m, r in cases for k in stages]))
with (
    gzip.open(ROOT / "opening.jsonl.gz", "wt") as f,
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
):
    for w, m, r in cases:
        ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
        jobs = {b: ds.job(b, r)[0] for b in (1, 64, 1024)}
        for k in stages:
            e = setup(ds, m, "L0", k, 1)
            for b, j in jobs.items():
                calls = bindings(e, tensor(j["data"]), 1)[0]
                runs = abba(calls, calls)
                print(w, b, k, runs[-1]["A"][1])
                record = dict(
                    stamp=stamp,
                    w=w,
                    route=r,
                    b=b,
                    stage=k,
                    runs=runs,
                    kernel=e.artifact.manifest["kernels"][0],
                )
                print(json.dumps(record), file=f, flush=True)
            del e, calls
            torch.cuda.empty_cache()
