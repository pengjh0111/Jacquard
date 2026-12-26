"""Exclude resident code, then vary only the launch storage on the restricted cubin."""

import json
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from jacquard import driver
from trials import Dataset, compare, env, jobs_for

import build


def compile_one(job):
    w, m = job
    src = build.path(w, m, "L0")
    dest = build.path(w, m, "restricted")
    if (dest / "OK").exists():
        return
    shutil.copytree(src, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK"))
    schedule = build.load(src).schedule
    assert all(e["kind"] != "resident" for e in schedule["runtime"]["tables"]["strategy"])
    assert schedule["runtime"]["ablation"]["strategy"] == "auto"
    h = Path("jq/l2/ctrl/expert.cuh")
    text = (driver.package_dir() / "include" / h).read_text()
    lib = dest / "include"
    text = text.replace("  alignas(1024) uint8_t resident[Config::residentBytes];", "")
    i = text.index("    if (resident) {")
    j = text.index("    auto supply =", i)
    text = text[:i] + "    if (resident) __trap();\n" + text[j:]
    text = text.replace("resident ? sm.resident : nullptr", "nullptr")
    assert "sm.resident" not in text
    (lib / h).parent.mkdir(exist_ok=True, parents=True)
    (lib / h).write_text(text)
    code = (src / "kernel.cu").read_text()
    meta = build.load(src).manifest
    reserve = int(re.search(r"int residentBytes=(\d+);", code)[1])
    reduced = meta["kernels"][0]["smem_bytes"] - reserve
    code = code.replace(
        "sizeof(Storage)<=Config::smem", "sizeof(Storage)<=Config::smem-Config::residentBytes"
    )
    (dest / "kernel.cu").write_text(code)
    cmd = driver._toolchain(meta["target"]["nvcc_arch"], [])
    cmd.insert(1, "-I" + str(lib))
    log = driver._run([*cmd, "-o", str(dest / "kernel.cubin"), str(dest / "kernel.cu")])
    assert not re.search(r"\bC75(?:07|08|09|10|15)\b", log)
    driver._resources(meta, log)
    (dest / "manifest.json").write_text(json.dumps(meta))
    other = build.path(w, m, "smaller")
    shutil.copytree(dest, other, dirs_exist_ok=True)
    meta["kernels"][0]["smem_bytes"] = reduced
    (other / "manifest.json").write_text(json.dumps(meta))
    for p in [dest, other]:
        (p / "OK").touch()
    print(w, m, reserve, reduced, flush=True)


inputs = [(w, m) for w in ("W1", "W4", "W5") for m in ("internal", "external")]
with ThreadPoolExecutor(6) as pool:
    list(pool.map(compile_one, inputs))
env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    for w, m in inputs:
        ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
        jobs = jobs_for(ds, m)
        for a, b, label in [("L0", "restricted", "remove"), ("restricted", "smaller", "size")]:
            compare(ds, m, a, b, label, {}, jobs, stamp)
            torch.cuda.empty_cache()
