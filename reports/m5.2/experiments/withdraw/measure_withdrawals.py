"""Single-mechanism reversals against final, fixed external schedules in disposable copies."""

import gzip
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jacquard.driver as drv
import torch
from collect import Dataset, abba, bindings, env, setup, tensor
from compare.run import clocks
from measure_core import admit

from build import ROOT, load, path


def source(revision, name):
    return subprocess.check_output(["git", "show", revision + ":lib/jq/l2/" + name], text=True)


def build(job):
    w, case = job
    a = path(w, "external", "L0", "prod")
    d = path(w, "external", "L0", case)
    if (d / "OK").exists():
        return
    shutil.copytree(a, d, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK"))
    shutil.copytree("lib", d / "lib", dirs_exist_ok=True)
    ctrl = d / "lib/jq/l2/ctrl"
    m = load(a).manifest
    if case in ("epoch", "wide", "block", "wide_block"):
        from alternatives import vary

        assert all(
            r.get("token_rows") == 128 for r in load(a).schedule["runtime"]["tables"]["strategy"]
        )
        vary(d, case)
    elif case in ("cache", "parallel"):
        from decode import instrument

        instrument(ctrl, case)
    elif case == "general":
        p = ctrl / "bootstrap.cuh"
        s = p.read_text()
        begin = s.index("    bool different = false;")
        end = s.index("    for (unsigned j = lo; j < hi; ++j)\n      limits[j]", begin)
        p.write_text(s[:begin] + s[end:])
    elif case == "row":
        patch = subprocess.check_output(
            ["git", "diff", "0c38ec9", "76c16aa", "--", "lib/jq/l2/ctrl/expert.cuh"]
        )
        subprocess.run(["git", "apply", "-"], cwd=d, input=patch, check=True)
    elif case == "single_bank":
        p = ctrl.parents[1] / "l1/counters.cuh"
        old = subprocess.check_output(["git", "show", "76c16aa:lib/jq/l1/counters.cuh"], text=True)
        p.write_text(
            old.replace(
                "  // All CTAs",
                """  __device__ static Counters active(unsigned* storage,unsigned,const unsigned*) {
    return {storage};
  }
  __device__ __forceinline__ void depart(unsigned done,unsigned* generation,
                                         uint64_t* leases,unsigned capacity) const {
    resetLastCTA(done,gridDim.x,generation,leases,capacity);
  }
  // All CTAs""",
            )
        )
    elif case == "elect":
        p = ctrl / "expert.cuh"
        code = p.read_text()
        start = code.index("    for (unsigned i = threadIdx.x / warpSize; i < count;")
        stop = code.index("  template <class Log> __device__ void begin", start)
        p.write_text(
            code[:start]
            + """    unsigned first=d.tail;
    __syncthreads();
    if (!threadIdx.x)
      for (unsigned i=0; i<count; ++i)
        if (!d.expand(context,log,true)) break;
    __syncthreads();
    for (unsigned i=first + threadIdx.x/warpSize; i<d.tail; i+=blockDim.x/warpSize)
      prime(i,context.preissue);
    __syncthreads();
  }
"""
            + code[stop:]
        )
    elif case == "serial":
        p = ctrl.parent / "route/combine_unit.cuh"
        # Retain the acquire-to-reader warp synchronization in this control.
        old = source("27a04ae^", "route/combine_unit.cuh")
        p.write_text(
            old.replace(
                "        sum(block, tile);", "        __syncwarp();\n        sum(block, tile);"
            )
        )
    elif case == "one_sum":
        p = ctrl.parent / "route/combine_unit.cuh"
        p.write_text(
            p.read_text().replace(
                "int columns = min(int(warpSize), width / lengthV);", "int columns = warpSize;"
            )
        )
    elif case == "early_credit":
        (ctrl / "controller.cuh").write_text(source("cdf6d75^", "ctrl/controller.cuh"))
    elif case == "dense_parts":
        # Only the token-major 128 by 64 default can reach a split in these schedules.
        s = load(a).schedule
        assert all(
            r["width"] == 64 and r["token_rows"] == 128 for r in s["runtime"]["tables"]["strategy"]
        )
        p = ctrl / "expert.cuh"
        code = p.read_text()
        first = code.index("      auto tile = uint64_t(l.offset)")
        last = code.index("      unsigned event =", first)
        code = (
            code[:first]
            + """      uint64_t block = uint64_t(l.expert) * (C::maxTokens / 64) + l.block;
      auto tile = block * (C::upRows + C::downRows) + row;
      auto ptr = data.partials + tile * rows * 64 * C::maxParts;
"""
            + code[last:]
        )
        p.write_text(
            code.replace(
                "fragment.part.target, math.acc, l.count);", "fragment.part.target, math.acc, 64);"
            )
        )
        # Keep all ordinary offsets unchanged. Append a non-overlapping full tile arena.
        layer = m["layer"]
        size = (
            (layer["hidden"] + 2 * layer["intermediate"])
            * layer["experts"]
            * s["limits"]["max_tokens"]
            * s["compile"]["kernel"]["max_parts"]
            * 4
        )
        arena = m["workspace"]
        start = (arena["bytes"] + 1023) // 1024 * 1024
        arena["bytes"] = start + size
        arena["buffers"]["partials"] = [start, size]
        kernel = d / "kernel.cu"
        kernel.write_text(
            re.sub(r"int partials=\d+;", f"int partials={start};", kernel.read_text())
        )
    else:
        raise ValueError(case)
    args = drv._toolchain(m["target"]["nvcc_arch"], [])
    args.insert(1, "-I" + str(d / "lib"))
    log = drv._run([*args, "-o", str(d / "kernel.cubin"), str(d / "kernel.cu")])
    drv._resources(m, log)
    (d / "manifest.json").write_text(json.dumps(m))
    if re.search(r"\bC75(?:07|08|09|10|15)\b", log) or any(
        v for k, v in m["kernels"][0]["resources"].items() if k != "registers"
    ):
        (d / "error").write_text(log)
        return
    (d / "OK").touch()


def trial(w, stamp):
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    jobs = [(r, b, ds.job(b, r)[0]) for b in (1, 16, 256, 1024) for r in ("uniform", "zipf:1.2")]
    layers = max(j["layers"] for _, _, j in jobs)
    current = setup(ds, "external", "L0", "prod", layers)
    for case in cases:
        d = path(w, "external", "L0", case)
        if not (d / "OK").exists():
            yield dict(stamp=stamp, w=w, case=case, rejected=(d / "error").read_text())
            continue
        control = setup(ds, "external", "L0", case, layers)
        for r, b, job in jobs:
            data = tensor(job["data"])
            a = bindings(control, data, job["layers"])[0]
            c = bindings(current, data, job["layers"])[0]
            for i, (left, right) in enumerate(zip(a, c, strict=True)):
                raw = left()
                if not i:
                    _, error = admit(control, data, raw, ds, tensor(ds.state(0)))
                assert torch.equal(raw, right()), (w, r, b, case, i)
            start = clocks()
            runs = abba(a, c)
            print(w, r, b, case, runs[-1]["A"][1] / runs[-1]["B"][1])
            yield dict(
                stamp=stamp,
                w=w,
                route=r,
                b=b,
                case=case,
                layers=len(a),
                max_abs=error,
                before=start,
                after=clocks(),
                runs=runs,
                resources=control.artifact.manifest["kernels"][0]["resources"],
                workspace=control.artifact.manifest["workspace"]["bytes"],
            )
        del control, a, c, left, right
        torch.cuda.empty_cache()


cases = ["general", "row", "serial", "one_sum", "early_credit", "dense_parts"]
archive = "withdraw"
if os.environ.get("JQ_COUNTER_COMPARE"):
    cases = ["epoch", "wide", "block", "wide_block"]
    archive = "counters"
elif os.environ.get("JQ_DECODE_COMPARE"):
    cases = ["cache", "parallel"]
    archive = "decode"
elif os.environ.get("JQ_PREFIX_COMPARE"):
    archive = "entry"
    cases = ["single_bank", "elect"]
ws = ["W1", "W5"]
with ThreadPoolExecutor(6) as pool:
    list(pool.map(build, [(w, k) for w in ws for k in cases]))
env.require_idle(0)
stamp = env.stamp()
assert not stamp["dirty"]
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
with (
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
    gzip.open(ROOT / f"{archive}.jsonl.gz", "wt") as f,
):
    for w in ws:
        for row in trial(w, stamp):
            print(json.dumps(row), file=f, flush=True)
        torch.cuda.empty_cache()
