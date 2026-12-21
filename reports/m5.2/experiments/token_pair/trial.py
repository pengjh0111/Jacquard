"""Specialize the isolated wide pair for two transposed 64-token fragments."""

import gzip
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jacquard.driver as driver
import torch
from collect import Dataset, abba, bindings, env, setup, tensor
from measure_core import admit
from sweep import jobs

from build import ROOT, load, path


def build(job):
    w, m = job
    base = path(w, m, "pairwide")
    dest = path(w, m, "tokenpair")
    if (dest / "OK").exists():
        return
    art = load(base)
    c = art.schedule["compile"]
    assert c["kernel"]["warpgroups"] == 2 and c["fragments"]["capacity"] == 1
    assert c["pool"]["page_k"] == [64, 64] and c["pool"]["window"] == 2
    (strat,) = art.schedule["runtime"]["tables"]["strategy"]
    assert strat["width"] == 128 and strat["sharing"] == "weight"
    assert not art.manifest["layer"]["shared_intermediate"]
    shutil.copytree(base, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK"))
    shutil.copytree("lib", dest / "lib", dirs_exist_ok=True)
    patch = Path(__file__).with_name("geometry.patch").resolve()
    subprocess.run(["git", "apply", str(patch)], cwd=dest, check=True)
    src = dest / "kernel.cu"
    text = src.read_text()
    assert text.count("case 168:fn.template operator()<64,1,false,mma::Share::weight>") == 1
    src.write_text(
        text.replace("<64,1,false,mma::Share::weight>", "<128,1,true,mma::Share::weight>")
    )
    manifest = art.manifest
    args = driver._toolchain(manifest["target"]["nvcc_arch"], [])
    args.insert(1, "-I" + str(dest / "lib"))
    log = driver._run([*args, "-o", str(dest / "kernel.cubin"), str(src)])
    driver._resources(manifest, log)
    (dest / "manifest.json").write_text(json.dumps(manifest))
    if re.search(r"\bC75(?:07|08|09|10|15)\b", log) or any(
        v for k, v in manifest["kernels"][0]["resources"].items() if k != "registers"
    ):
        (dest / "error").write_text(log)
        print(w, m, "rejected", manifest["kernels"][0]["resources"])
        return
    (dest / "OK").touch()


def geometry(plan):
    pages = weight = acts = work = 0
    for lease in plan["leases"]:
        assert lease["issues"] == 1 and lease["end_ns"] >= lease["issue_ns"]
        n = lease["end"] - lease["begin"]
        k = lease["stop"] - lease["page"]
        pages += n * k
        work += n
        weight += n * k * (lease["token_rows"] or 64 * lease["states"]) * 64 * 2
        acts += n * k * lease["width"] * 64 * 2
    return dict(
        leases=len(plan["leases"]),
        units=work,
        pages=pages,
        weight=weight,
        activation_capacity=acts,
        tail_ns=max(lease["end_ns"] for lease in plan["leases"])
        - min(lease["issue_ns"] for lease in plan["leases"]),
    )


def trial(w, m):
    dest = path(w, m, "tokenpair")
    if not (dest / "OK").exists():
        yield dict(stamp=stamp, w=w, mode=m, error=(dest / "error").read_text())
        return
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    points = [(b, r, ds.job(b, r)[0]) for x, y, _, b, r, _ in jobs() if (w, m) == (x, y)]
    engines = {
        k: setup(ds, m, k, "prod", max(z["layers"] for _, _, z in points))
        for k in ("L0", "pairwide", "tokenpair")
    }
    for b, r, job in points:
        data = tensor(job["data"])
        calls = {}
        plans = {}
        max_abs = 0
        ref = []
        for k, engine in engines.items():
            calls[k], _, args = bindings(engine, data, job["layers"])
            plan = engine.dump_plan(b, args)
            plans[k] = geometry(plan)
            if k == "tokenpair":
                assert all(
                    lease["token_rows"] == 128 and lease["width"] == 128 for lease in plan["leases"]
                )
            for i, call in enumerate(calls[k]):
                result, error = admit(engine, data, call(), ds, tensor(ds.state(i)))
                max_abs = max(max_abs, error)
                other = call()
                assert torch.equal(result, other[0] if m == "internal" else other)
                if k == "L0":
                    ref.append(result)
                plans[k][f"equal_{i}"] = torch.equal(result, ref[i])
        test = calls["tokenpair"]
        runs = abba(calls["L0"], test)
        paired = abba(calls["pairwide"], test)
        print(w, m, b, r, runs[-1]["A"][1], runs[-1]["B"][1], paired[-1]["A"][1])
        yield dict(
            stamp=stamp,
            w=w,
            mode=m,
            b=b,
            route=r,
            layers=len(ref),
            max_abs=max_abs,
            plans=plans,
            runs=runs,
            paired=paired,
            resources=engines["tokenpair"].artifact.manifest["kernels"][0]["resources"],
        )


os.environ["JQ_TILES_ONLY"] = "pairwide"
variants = sorted({(w, m) for w, m, *_ in jobs()})
with ThreadPoolExecutor(5) as pool:
    list(pool.map(build, variants))
env.require_idle(0)
stamp = env.stamp()
stamp.update(
    seed=919,
    uuid=str(torch.cuda.get_device_properties(0).uuid),
    patch="experiments/token_pair/geometry.patch",
)
assert not stamp["dirty"]
with (
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
    gzip.open(ROOT / "tokenpair.jsonl.gz", "wt") as f,
):
    for v in variants:
        for row in trial(*v):
            print(json.dumps(row), file=f, flush=True)
        torch.cuda.empty_cache()
