"""Single-invocation frame histories for both reservation policies."""

import json
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from collect import ROOT, Dataset, bindings, clock, env, setup, tensor, time_calls
from jacquard import driver

import build


def compile_one(job):
    w, policy = job
    src = build.path(w, "internal", "L0")
    dest = build.path(w, "internal", "L0", policy)
    if (dest / "OK").exists():
        return
    shutil.copytree(src, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK"))
    lib = dest / "include"

    def patch(name, changes):
        path = Path("jq") / name
        code = (driver.package_dir() / "include" / path).read_text()
        if name.endswith("dispatch.cuh") and policy == "protected":
            assert code.count("reserveUnits, firstRequest()") == 3
            code = code.replace("reserveUnits, firstRequest()", "reserveUnits, head == tail")
        for old, new in changes:
            assert code.count(old) == 1, old
            code = code.replace(old, new)
        (lib / path).parent.mkdir(parents=True, exist_ok=True)
        (lib / path).write_text('#include "jq/common/timing.cuh"\n' + code)

    patch(
        "l2/ctrl/dispatch.cuh",
        [
            ("if (!w)\n      return false;", "if (!w) {timing::mark(108,tail);return false;}"),
            ("if (!reserved) {", "if (!reserved) {timing::mark(109,tail);"),
            ("Ref(head).store(++first,", "timing::mark(130,first); Ref(head).store(++first,"),
            (
                "if (tail - head == Capacity || tail - retired == tickets ||",
                "if (tail-head==Capacity) timing::mark(105,tail);\n"
                "    if (tail - head == Capacity || tail - retired == tickets ||",
            ),
        ],
    )
    patch(
        "l1/ready.cuh",
        [
            (
                "if (!tryLock())\n      return false;\n    bool found",
                "if (!tryLock()) { timing::mark(101); return false; }\n    "
                "auto queued=count; bool found",
            ),
            (
                "unlock();\n    return found;",
                "unlock(); if (!found) timing::mark(queued?104:102); return found;",
            ),
        ],
    )
    patch(
        "l2/mma/fragment.cuh",
        [
            ("uint64_t full, firstMma, lastMma;", "uint64_t full, firstMma, lastMma, lastIssue;"),
            (
                "Shape::step(math, w, a, half);",
                "Shape::step(math,w,a,half);\n"
                "      if (wait && i+1==pages) wait->lastIssue=l0::globaltimer_ns();",
            ),
        ],
    )
    patch(
        "l2/ctrl/expert.cuh",
        [
            (
                "timing::mark(77, l.id);",
                """timing::mark(77, l.id);
      timing::mark(131,item.key,sample.lastIssue);
      timing::mark(132,fragment.unit);
      timing::mark(133,item.page | (fragment.part.index<<16));
      timing::mark(134,unsigned(item.variant) | (unsigned(l.variant.strategy)<<8) |
                       (unsigned(w.base)<<16));""",
            ),
        ],
    )
    source = (src / "kernel.cu").read_text()
    old = "auto epoch=*generation;"
    assert source.count(old) == 1
    source = source.replace(
        "int valid=*p.valid_tokens;", "int valid=*p.valid_tokens; timing::cta(136,valid);"
    )
    (dest / "kernel.cu").write_text(source.replace(old, old + " timing::cta(135,epoch);"))
    meta = build.load(src).manifest
    cmd = driver._toolchain(meta["target"]["nvcc_arch"], ["-DJQ_KERNEL_TIMING"])
    cmd.insert(1, "-I" + str(lib))
    log = driver._run([*cmd, "-o", str(dest / "kernel.cubin"), str(dest / "kernel.cu")])
    assert not re.search(r"\bC75(?:07|08|09|10|15)\b", log)
    driver._resources(meta, log)
    (dest / "manifest.json").write_text(json.dumps(meta))
    (dest / "OK").touch()
    print(job, meta["kernels"][0]["resources"])


def run(w, policy):
    from intervals import decode

    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    prod = setup(ds, "internal", "L0" if policy == "rotation" else "L0-reserve", "prod", 1)
    probe = setup(ds, "internal", "L0", policy, 1)
    k = probe.artifact.manifest["kernels"][0]
    for b in (1, 4, 16, 32, 64, 256, 1024):
        path = ROOT / f"handoff-{w}-{policy}-{b}.json"
        if path.exists():
            continue
        data = tensor(ds.job(b, "natural")[0]["data"])
        calls, _, args = bindings(prod, data, 1)
        x = calls[0]()
        timed, read = clock(probe, args)
        observed = time_calls([timed])["median"]
        base = time_calls(calls)["median"]
        y, stamps, events = read()
        assert all(torch.equal(a, c) for a, c in zip(x, y, strict=True))
        info = decode(stamps, events, k, probe.artifact.manifest["layer"]["experts"])
        path.write_text(
            json.dumps(
                dict(
                    stamp=stamp,
                    w=w,
                    r="natural",
                    b=b,
                    policy=policy,
                    kernel=k,
                    plain=base,
                    instrumented=observed,
                    **info,
                )
            )
        )
        print(w, b, policy, info["units"], info["overlap"], info["failures"])


jobs = [(w, policy) for w in ("W1", "W5", "W4") for policy in ("rotation", "protected")]
with ThreadPoolExecutor(6) as pool:
    list(pool.map(compile_one, jobs))
env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    for job in jobs:
        run(*job)
        torch.cuda.empty_cache()
