"""Recheck each new block of a multi-unit consumer before acquiring its window."""

import json
import os
import re
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from jacquard import driver
from trials import ROOT, Dataset, abba, admit, bindings, check, clocks, env, jobs_for, setup, tensor

import build


def compile_one(job):
    w, m = job
    src = build.path(w, m, "L0")
    dest = build.path(w, m, "unit")
    if (dest / "OK").exists():
        return
    shutil.copytree(src, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK"))
    lib = dest / "include"
    h = Path("jq/l2/ctrl/dispatch.cuh")
    code = (driver.package_dir() / "include" / h).read_text()
    original = """      if (current.projection)
        return HiddenReady{c.counters, c.hBase}(current, b.hOffset(current.expert),
                                                b.hTarget(current.expert), BandWords,
                                                BandWords && current.expert != b.E);"""
    assert original in code
    code = code.replace(
        original, "      if (current.projection) return canRead(c,current,current.begin);"
    )
    before = "  __device__ bool firstRequest()"
    code = code.replace(
        before,
        """  __device__ bool canRead(const DispatchContext &c, Lease l, unsigned unit) {
    auto &b=c.bootstrap;
    l.begin=unit;
    l.end=unit+1;
    return HiddenReady{c.counters,c.hBase}(l,b.hOffset(l.expert),b.hTarget(l.expert),
                                          BandWords, BandWords && l.expert!=b.E);
  }
"""
        + before,
    )
    match = "    if (cursor != l.begin)\n      c.bootstrap.locate(l, cursor);"
    assert code.count(match) == 1
    code = code.replace(
        match,
        """    if (cursor != l.begin) {
      if (l.projection && cursor-l.begin<l.blocks && !canRead(c,l,cursor)) return false;
      c.bootstrap.locate(l,cursor);
    }""",
    )
    (lib / h).parent.mkdir(exist_ok=True, parents=True)
    (lib / h).write_text(code)
    meta = build.load(src).manifest
    cmd = driver._toolchain(meta["target"]["nvcc_arch"], [])
    cmd.insert(1, "-I" + str(lib))
    log = driver._run([*cmd, "-o", str(dest / "kernel.cubin"), str(dest / "kernel.cu")])
    assert not re.search(r"\bC75(?:07|08|09|10|15)\b", log)
    driver._resources(meta, log)
    (dest / "manifest.json").write_text(json.dumps(meta))
    (dest / "OK").touch()
    print(job, meta["kernels"][0]["resources"])


def records(p):
    keys = (
        "id owner executor expert begin end page "
        "stop blocks width states token_rows projection first_parts last_parts"
    ).split()
    return [[x[k] for k in keys] for x in p["leases"]]


def check_access(p):
    # The experimental issue timestamp covers only the first block. A later
    # block can be published after issue but must still precede completion.
    counts = Counter(i for token in p["ids"] for i in token if i >= 0)
    stride = p["hidden_stride"]
    rows = {lease["expert"]: lease["rows"] for lease in p["leases"] if not lease["projection"]}
    multi = advanced = 0
    for lease in p["leases"]:
        assert (
            lease["issues"] == 1
            and lease["owner"] == lease["executor"]
            and 0 < lease["issue_ns"] <= lease["start_ns"] <= lease["end_ns"]
        )
        if not lease["projection"]:
            continue
        expert = lease["expert"]
        bands = rows[expert] if expert != p["layer"]["experts"] else 1
        offset = sum(n for i, n in counts.items() if i < expert)
        blocks = min(lease["blocks"], lease["end"] - lease["begin"])
        multi += int(blocks > 1)
        times = []
        for u in range(lease["begin"], lease["begin"] + blocks):
            base = (offset + (u % lease["blocks"]) * lease["width"]) * stride
            first = base + lease["page"] * bands // lease["pages"]
            last = base + (lease["stop"] * bands + lease["pages"] - 1) // lease["pages"]
            stamps = p["hidden_ns"][first:last]
            assert len(stamps) == last - first and min(stamps) > 0
            times.append(max(stamps))
        assert times[0] <= lease["issue_ns"] and max(times) <= lease["end_ns"]
        advanced += int(max(times) > lease["issue_ns"])
    return dict(multi=multi, advanced=advanced)


def measure(job):
    w, m = job
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    jobs = jobs_for(ds, m)
    if w in ("W2", "W3", "W4"):
        jobs = {k: v for k, v in jobs.items() if k[1] == 1024}
    layers = max(j["layers"] for j in jobs.values())
    a, b = [setup(ds, m, k, "prod", layers) for k in ("L0", "unit")]
    for (r, n), case in jobs.items():
        dest = ROOT / f"unit-{w}-{r}-{n}.json"
        if dest.exists():
            continue
        data = tensor(case["data"])
        A, _, args = bindings(a, data, case["layers"])
        B = bindings(b, data, case["layers"])[0]
        original = a.dump_plan(n, args)
        check(original)
        modified = b.dump_plan(n, args)
        assert records(original) == records(modified)
        detail = check_access(modified)
        assert torch.equal(original["output"], modified["output"])
        for i, (left, right) in enumerate(zip(A, B, strict=True)):
            v = left()
            admit(a, data, v, ds, tensor(ds.state(i)))
            for _ in range(2):
                y = right()
                if m == "internal":
                    assert all(torch.equal(s, t) for s, t in zip(v, y, strict=True))
                else:
                    assert torch.equal(v, y)
        start = clocks()
        times = abba(A, B)
        dest.write_text(
            json.dumps(
                dict(
                    stamp=stamp,
                    w=w,
                    b=n,
                    r=r,
                    detail=detail,
                    arm="L0",
                    label="unit",
                    layers=len(A),
                    before=start,
                    after=clocks(),
                    abba=times,
                    kernels=[e.artifact.manifest["kernels"][0] for e in (a, b)],
                )
            )
        )
        print(w, r, n, detail, times[-1]["A"][1] / times[-1]["B"][1])


cases = [(w, m) for w in ("W1", "W5", "W4", "W2", "W3") for m in ("internal", "external")]
with ThreadPoolExecutor(6) as pool:
    list(pool.map(compile_one, cases))
env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    for key in cases:
        measure(key)
        torch.cuda.empty_cache()
