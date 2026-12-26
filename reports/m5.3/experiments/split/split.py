"""Force two equal placement budgets and record physical group overlap."""

import json
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from collect import clock, configure
from jacquard import driver
from trials import ROOT, Dataset, abba, admit, bindings, check, clocks, env, setup, tensor

import build


# Routed ranges store a local ordinal. Stride holds the global start.
# Shared ranges retain their native absolute indexing. A cyclic shift of
# odd ordinals permutes exactly the second halves within this projection.
def rewrite(code, remote):
    replacements = [
        ("    auto a = b.interval(cfg, p, c.owner);", ""),
        ("{a.first, a.end, 1};", "{2*c.owner, b.prefix[b.E].leases.v[p], b.routed(cfg,p)};"),
        (
            """        if (ready(range.first))
          return {range.first, i, 0};""",
            """        unsigned id=range.first;
        if (i & 1) {
          if (range.end & 1) __trap();
          if (CROSS && (id & 1)) {
            const unsigned delta=range.end/2 % b.W == 1 ? 4 : 2;
            id+=delta;
            if (id >= range.end) id-=range.end;
          }
          id+=range.stride;
        }
        if (ready(id)) {
          if ((i&1) && (current.part.target!=2 || current.end-current.begin!=1)) __trap();
          return {id,i,0};
        }""".replace("CROSS", str(int(remote))),
        ),
        ("          prepare(range.first);", "          prepare(id);"),
        (
            "        range.first += range.stride;",
            "        range.first += (k.source&1) ? ((range.first&1)?2*b.W-1:1) : range.stride;",
        ),
    ]
    for old, new in replacements:
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    return code


def compile_one(job):
    w, label, kind = job
    src = build.path(w, "internal", "L0")
    dest = build.path(w, "internal", label, kind)
    if (dest / "OK").exists():
        return
    shutil.copytree(src, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK"))
    lib = dest / "include"
    h = Path("jq/l2/ctrl/dispatch.cuh")
    code = (driver.package_dir() / "include" / h).read_text()
    (lib / h).parent.mkdir(exist_ok=True, parents=True)
    (lib / h).write_text(rewrite(code, label == "across"))
    meta = build.load(src).manifest
    opts = ["-DJQ_KERNEL_TIMING"] if kind == "time" else []
    cmd = driver._toolchain(meta["target"]["nvcc_arch"], opts)
    cmd.insert(1, "-I" + str(lib))
    log = driver._run([*cmd, "-o", str(dest / "kernel.cubin"), str(dest / "kernel.cu")])
    assert not re.search(r"\bC75(?:07|08|09|10|15)\b", log)
    driver._resources(meta, log)
    (dest / "manifest.json").write_text(json.dumps(meta))
    (dest / "OK").touch()
    print(job, meta["kernels"][0]["resources"])


def verify(plan, standard, remote):
    assert not plan["migrations"] and not plan["mode_changes"]
    assert plan["ids"] == standard["ids"]
    fields = (
        "id expert projection begin end width count offset page stop "
        "part first_parts last_parts strategy token_rows"
    ).split()
    workers = plan["workers"]
    shared = plan["layer"]["experts"]
    for a, b in zip(plan["leases"], standard["leases"], strict=True):
        assert all(a[k] == b[k] for k in fields)
        assert a["issues"] == 1 and 0 < a["issue_ns"] <= a["start_ns"] <= a["end_ns"]
        assert a["owner"] == a["executor"]
        if a["expert"] == shared:
            assert a["owner"] == b["owner"]
    pairs = []
    for p in range(2):
        items = [
            lease
            for lease in plan["leases"]
            if lease["projection"] == p and lease["expert"] != shared
        ]
        n = len(items) // 2
        assert len(items) == 2 * n and n > 2 and workers > 2
        shift = (2 if n % workers == 1 else 1) if remote else 0
        for i in range(n):
            left, right = items[2 * i : 2 * i + 2]
            assert left["owner"] == i % workers and right["owner"] == ((i - shift) % n) % workers
            assert left["part"] == 0 and right["part"] == 1
            assert (left["executor"] != right["executor"]) == remote
            pairs.append([left["id"], right["id"]])
    return pairs


def observe(engine, args, plan, pairs):
    _, read = clock(engine, args)
    result, stamps, data = read()
    assert torch.equal(result[0], plan["output"])
    data[:, 1] -= stamps[:, 0].min()
    ids, first, last = [data[data[:, 2] == code] for code in (77, 75, 76)]
    assert len(ids) == len(plan["leases"]) and np.array_equal(ids[:, 0], first[:, 0])
    assert np.array_equal(last[:, 0], first[:, 0]) and np.array_equal(first[:, 3], last[:, 3])
    indices = np.argsort(ids[:, 3])
    assert np.array_equal(ids[indices, 3], np.arange(len(indices)))
    leaders = ids[indices, 0]
    warps = engine.artifact.manifest["kernels"][0]["threads"] // 32
    assert np.array_equal(leaders // warps, [lease["executor"] for lease in plan["leases"]])
    assert np.all(leaders % 4 == 0)
    a, b = np.array(pairs).T
    lo, hi = first[indices, 1], last[indices, 1]
    overlap = np.minimum(hi[a], hi[b]) - np.maximum(lo[a], lo[b])
    different = leaders[a] != leaders[b]
    assert np.all(overlap[~different] <= 0)
    return dict(
        tiles=len(pairs),
        distinct_groups=int(different.sum()),
        concurrent=int((overlap > 0).sum()),
        group_count=len(np.unique(leaders)),
        max_records=int(np.bincount(data[:, 0]).max()),
        sample=np.stack([a, b, leaders[a], leaders[b], lo[a], hi[a], lo[b], hi[b]], axis=1)[
            :4
        ].tolist(),
    )


def trial(w):
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    jobs = {b: ds.job(b, "natural")[0] for b in (1, 16, 32, 64, 1024)}
    layers = max(j["layers"] for j in jobs.values())
    engines = [
        setup(ds, "internal", label, "prod", layers) for label in ("L0", "together", "across")
    ]
    probes = [setup(ds, "internal", label, "time", 1) for label in ("together", "across")]
    end = engines[0].artifact.schedule["limits"]["max_tokens"]
    changes = {"tables.sigma": 0, "tables.lease_target": [dict(end=end, cost=1)]}
    for e in [*engines, *probes]:
        configure(e, changes)
    for b, job in jobs.items():
        dest = ROOT / f"split-{w}-{b}.json"
        if dest.exists():
            continue
        data = tensor(job["data"])
        calls = [bindings(e, data, job["layers"]) for e in engines]
        args = calls[0][2]
        plans = [e.dump_plan(b, args) for e in engines]
        check(plans[0])
        evidence = []
        for i, probe in enumerate(probes):
            plan = plans[i + 1]
            pairs = verify(plan, plans[0], i == 1)
            evidence.append(observe(probe, args, plan, pairs))
        A, B, C = [c[0] for c in calls]
        for i, (x, y, z) in enumerate(zip(A, B, C, strict=True)):
            ref = x()
            admit(engines[0], data, ref, ds, tensor(ds.state(i)))
            for other in [y, z]:
                for _ in range(2):
                    assert all(torch.equal(a, c) for a, c in zip(ref, other(), strict=True))
        before = clocks()
        comparison = abba(B, C)
        original = abba(A, B)
        row = dict(
            stamp=stamp,
            w=w,
            b=b,
            r="natural",
            arm="together",
            label="across",
            changes=changes,
            probes=evidence,
            layers=len(A),
            before=before,
            after=clocks(),
            abba=comparison,
            original=original,
            kernels=[e.artifact.manifest["kernels"][0] for e in [*engines, *probes]],
        )
        dest.write_text(json.dumps(row))
        print(
            w,
            b,
            comparison[-1]["A"][1] / comparison[-1]["B"][1],
            [(e["tiles"], e["concurrent"]) for e in evidence],
        )


workloads = ["W1", "W5", "W4"]
with ThreadPoolExecutor(6) as pool:
    list(
        pool.map(
            compile_one,
            [
                (w, k, f)
                for w in workloads
                for k in ("together", "across")
                for f in ("prod", "time")
            ],
        )
    )
env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    for w in workloads:
        trial(w)
        torch.cuda.empty_cache()
