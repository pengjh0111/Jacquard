"""Freeze cuts and page prices before comparing capacity, prefetch and MMA depth."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from jacquard import driver
from trials import ROOT, Dataset, abba, admit, bindings, clocks, env, setup, stats, tensor

import build


def schedule(w, m, n):
    base = "L2" if n == "single" else "L0"
    s = build.load(build.path(w, m, base)).schedule
    c, rt = s["compile"], s["runtime"]
    if n == "single":
        c["fragments"].update(capacity=1, scan_limit=1)
        rt["fragments"]["scan_limit"] = 1
        rt["mode_lookahead"] = 1
        rt["pool"]["preissue"]["fragments"] = 1
    else:
        assert c["pool"]["window"] == 3
        for f in c["modes"]:
            if n == "inflight":
                f["mma_inflight"] = 2
            else:
                c["pool"]["window"] = 2
                f.update(reserved_activation=2, reserved_slots=2)
        if n == "shallow":
            rt["pool"]["preissue"]["depth"] = 2
    return s


def serial(*args, **kwargs):
    with build.lock:
        return orig(*args, **kwargs)


orig = driver.export
driver.export = serial
build.schedule = schedule


def compile_all(w):
    for name in ("single", "shallow", "inflight"):
        if name != "single" and w == "W4":
            continue
        args = (w, "internal", name, "prod")
        build.build(args)
        assert (build.path(*args) / "OK").exists(), args


def run(w, stamp):
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    jobs = {n: ds.job(n, "natural")[0] for n in (1, 16, 64, 1024)}
    layers = max(j["layers"] for j in jobs.values())
    grid = [("single", "L2", feed, 1, 1, 1, 1, "frames-" + feed) for feed in ["self", "delegate"]]
    grid.extend(
        [("L2", "L2", "self", 1, 2, 2, 2, "scan"), ("L2", "L2", "self", 1, 1, 1, 2, "preissued")]
    )
    if w != "W4":
        for depth in (0, 2):
            grid.extend(
                [
                    ("shallow", "L0", "self", 1, 1, 2, 2, "window-prime" + str(depth)),
                    ("L0", "inflight", "self", 1, 1, 2, 2, "mma-prime" + str(depth)),
                ]
            )
    for left, right, feed, scan_a, scan_b, frames_a, frames_b, label in grid:
        a, b = [setup(ds, "internal", arm, "prod", layers) for arm in [left, right]]
        settings = []
        for e, scan, count in [(a, scan_a, frames_a), (b, scan_b, frames_b)]:
            cfg = e.artifact.schedule["compile"]
            n = int(label[-1]) if "prime" in label else 2
            options = dict(
                fragments=dict(scan_limit=scan),
                mode_lookahead=1,
                phi=0,
                pool=dict(preissue=dict(depth=n, fragments=count)),
                tables=dict(feed=[feed] * len(cfg["variants"])),
                ablation=dict(mode="compute", borrow=False, migrate=False),
            )
            e.set_runtime_schedule(options)
            res = e.artifact.manifest["kernels"][0]
            settings.append(dict(compiled=cfg, kernel=res, patch=options))
        for n, job in jobs.items():
            dest = ROOT / f"grid-{w}-{n}-{label}.json"
            if dest.exists():
                continue
            data = tensor(job["data"])
            A, _, args = bindings(a, data, job["layers"])
            B = bindings(b, data, job["layers"])[0]
            info, x = stats(a, n, args)
            other, y = stats(b, n, args)
            assert x == y and info == other
            for i, (f, g) in enumerate(zip(A, B, strict=True)):
                value = f()
                admit(a, data, value, ds, tensor(ds.state(i)))
                assert all(torch.equal(v, u) for v, u in zip(value, g(), strict=True))
            before = clocks()
            times = abba(A, B)
            rec = dict(
                w=w,
                r="natural",
                b=n,
                stamp=stamp,
                label=label,
                arm=left,
                other=right,
                settings=settings,
                equal_work=True,
                plan=info,
                layers=len(A),
                before=before,
                after=clocks(),
                abba=times,
            )
            dest.write_text(json.dumps(rec))
            print(w, n, label, times[-1]["A"][1] / times[-1]["B"][1])
        del a, b, A, B
        torch.cuda.empty_cache()


with ThreadPoolExecutor(3) as pool:
    list(pool.map(compile_all, ["W1", "W5", "W4"]))
env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    for key in ["W1", "W5", "W4"]:
        run(key, stamp)
