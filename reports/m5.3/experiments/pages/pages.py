"""Measure full projections at a common set of unsplit units and live K ranges."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from collect import ROOT, Dataset, abba, bindings, env, setup, tensor
from compare.run import clocks
from jacquard import driver
from jacquard.tools.plancheck import check
from measure_core import admit

import build


def schedule(w, m, n):
    if n.startswith("QK"):
        full = build.load(build.path(w, m, n[1:])).schedule
        full["compile"]["dispatch"] = "queue"
        return full
    a, b = map(int, n.split("-")[1:])
    native = build.load(build.path(w, m, "L0")).schedule
    return dict(
        compile=dict(
            dispatch="direct",
            controllers=1,
            kernel=dict(warpgroups=2),
            pool=dict(window=2, page_k=[a, b]),
            fragments=dict(capacity=1),
            variants=native["compile"]["variants"],
        ),
        runtime=dict(
            fragments=dict(scan_limit=1),
            mode_lookahead=1,
            pool=dict(preissue=dict(depth=1, fragments=1)),
        ),
    )


def serial(*args, **kwargs):
    with build.lock:
        return original(*args, **kwargs)


def compile_one(job):
    build.build(job)
    w, m, n, _ = job
    dest = build.path(*job)
    if not (dest / "OK").exists():
        assert (dest / "error").exists()
        return dict(w=w, setting=n, reason=(dest / "error").read_text())
    return dict(w=w, setting=n, compile=build.load(dest).schedule["compile"])


def domain(engine, b, args):
    p = engine.dump_plan(b, args)
    check(p)
    work = []
    for lease in p["leases"]:
        k = p["page_k"][lease["projection"]]
        assert lease["last_parts"] == 1
        work.append(
            tuple(
                lease[key]
                for key in (
                    "expert",
                    "projection",
                    "begin",
                    "end",
                    "count",
                    "offset",
                    "width",
                    "states",
                    "token_rows",
                    "strategy",
                )
            )
            + (lease["page"] * k, lease["stop"] * k)
        )
    return work, [lease["executor"] for lease in p["leases"]]


def trial(w, variant):
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    inputs = {b: ds.job(b, "natural")[0] for b in [1, 16, 64, 1024]}
    layers = max(j["layers"] for j in inputs.values())
    base = variant.split("-")[0] + "-64-64"
    left, right = [setup(ds, "internal", tag, "prod", layers) for tag in (base, variant)]
    settings = []
    for engine in (left, right):
        s = engine.artifact.schedule
        n = s["limits"]["max_tokens"]
        rt = dict(
            tables=dict(
                sigma=65536,
                lease_target=[dict(end=n, cost=1)],
                feed=["self"] * len(s["compile"]["variants"]),
                strategy=[
                    dict(
                        end=n,
                        kind="packed",
                        S=1,
                        token_rows=128,
                        width=64,
                        outer_width=8,
                        resident_width=8,
                    )
                ],
            )
        )
        engine.set_runtime_schedule(rt)
        settings.append(dict(patch=rt, kernel=engine.artifact.manifest["kernels"][0]))
    for b, job in inputs.items():
        path = ROOT / f"pages-{w}-{variant}-{b}.json"
        if path.exists():
            continue
        data = tensor(job["data"])
        A, _, args = bindings(left, data, job["layers"])
        B = bindings(right, data, job["layers"])[0]
        x, u = domain(left, b, args)
        y, v = domain(right, b, args)
        assert x == y
        changes = sum(i != j for i, j in zip(u, v, strict=True))
        for i, (a, c) in enumerate(zip(A, B, strict=True)):
            ref = a()
            admit(left, data, ref, ds, tensor(ds.state(i)))
            for _ in range(2):
                assert all(torch.equal(j, k) for j, k in zip(ref, c(), strict=True))
        before = clocks()
        times = abba(A, B)
        path.write_text(
            json.dumps(
                dict(
                    stamp=stamp,
                    w=w,
                    r="natural",
                    b=b,
                    arm=base,
                    label=variant,
                    settings=settings,
                    layers=len(A),
                    leases=len(x),
                    changed_workers=changes,
                    equal_cuts=True,
                    before=before,
                    after=clocks(),
                    abba=times,
                )
            )
        )
        print(w, b, variant, changes, times[-1]["A"][1] / times[-1]["B"][1])


original = driver.export
driver.export = serial
build.schedule = schedule
env.require_idle(0)
stamp = env.stamp()
stamp.update(uuid=str(torch.cuda.get_device_properties(0).uuid), seed=919)
assert not stamp["dirty"]
jobs = [
    (w, "internal", f"K-{a}-{b}", "prod")
    for w in ("W1", "W4", "W5")
    for a, b in ((64, 64), (128, 64), (64, 128), (128, 128), (256, 256))
]
with ThreadPoolExecutor(6) as pool:
    menu = list(pool.map(compile_one, jobs))
    extra = [
        (x["w"], "internal", "Q" + x["setting"], "prod")
        for x in menu
        if "reason" not in x and x["w"] != "W4"
    ]
    menu.extend(pool.map(compile_one, extra))
(ROOT / "pages.json").write_text(json.dumps(dict(stamp=stamp, menu=menu), indent=2))
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    for item in menu:
        if "reason" in item or item["setting"].endswith("-64-64"):
            continue
        trial(item["w"], item["setting"])
        torch.cuda.empty_cache()

        from trials import compare

        work = item["w"]
        ds = Dataset(work, Path(os.environ["JQ_CACHE"]), 919)
        cases = {("natural", b): ds.job(b, "natural")[0] for b in (1, 16, 64, 1024)}
        other = item["setting"]
        original_label = "Q" if other.startswith("QK") else "L0"
        compare(ds, "internal", original_label, other, "nativeK", {}, cases, stamp)
        torch.cuda.empty_cache()
