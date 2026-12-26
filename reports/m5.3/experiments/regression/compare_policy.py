"""Retest throughput losses with matched v7 cuts and the original worker count."""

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


def schedule(w, m, n):
    s = build.load(build.path(w, m, "L0")).schedule
    s["compile"]["dispatch"] = "queue"
    return s


def compile_one(job):
    w, m = job
    build.build((w, m, "Q", "prod"))
    a = build.path(w, m, "L0")
    b = build.path(w, m, "Q")
    assert (b / "OK").exists()
    assert (a / "runtime.bin").read_bytes() == (b / "runtime.bin").read_bytes()
    for arm in ["L0", "Q"]:
        src = build.path(w, m, arm)
        dest = build.path(w, m, arm + "-reserve")
        if (dest / "OK").exists():
            continue
        shutil.copytree(src, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK"))
        lib = dest / "include"
        header = Path("jq/l2/ctrl/dispatch.cuh")
        text = (driver.package_dir() / "include" / header).read_text()
        assert text.count("reserveUnits, firstRequest()") == 3
        out = lib / header
        out.parent.mkdir(exist_ok=True, parents=True)
        out.write_text(text.replace("reserveUnits, firstRequest()", "reserveUnits, head == tail"))
        manifest = build.load(src).manifest
        cmd = driver._toolchain(manifest["target"]["nvcc_arch"], [])
        cmd.insert(1, "-I" + str(lib))
        log = driver._run([*cmd, "-o", str(dest / "kernel.cubin"), str(dest / "kernel.cu")])
        assert not re.search(r"\bC75(?:07|08|09|10|15)\b", log)
        driver._resources(manifest, log)
        (dest / "manifest.json").write_text(json.dumps(manifest))
        (dest / "OK").touch()
        print(job, arm, manifest["kernels"][0]["resources"])


def plan(engine, n, args):
    p = engine.dump_plan(n, args)
    check(p)
    fields = (
        "id owner projection expert block begin end rows pages count "
        "offset width first_parts last_parts states strategy page stop blocks part token_rows"
    ).split()
    work = [[x[k] for k in fields] for x in p["leases"]]
    return work, dict(
        moves=len(p["migrations"]),
        switches=len(p["mode_changes"]),
        leases=len(work),
        moved=sum(x["owner"] != x["executor"] for x in p["leases"]),
        last=max(p["leases"], key=lambda x: x["end_ns"]),
    )


def run(w, m, seed, stamp, tail=False):
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), seed)
    routes = ["natural"] if m == "internal" else ["uniform", "zipf:1.2", "hot:8"]
    sizes = [1, 64, 128, 512, 1024] if seed == 7301 else [1, 64, 1024]
    if tail:
        sizes = [256, 512, 700, 1024]
    jobs = {(r, n): ds.job(n, r)[0] for r in routes for n in sizes}
    layers = max(job["layers"] for job in jobs.values())
    pairs = [
        ("rotate", "L0-reserve", "L0", {}),
        ("queueRotate", "Q-reserve", "Q", {}),
        ("direct", "Q", "L0", {}),
        ("scan", "Q", "Q", dict(fragments=dict(scan_limit=2))),
        ("migrate", "Q", "Q", dict(ablation=dict(migrate=True))),
        ("borrow", "Q", "Q", dict(ablation=dict(borrow=True))),
        (
            "all",
            "L0",
            "Q",
            dict(
                fragments=dict(scan_limit=2), ablation=dict(migrate=True, borrow=True, mode="auto")
            ),
        ),
    ]
    if tail:
        pairs = [
            ("rotate", "L0-reserve", "L0", {}),
            ("direct", "Q", "L0", {}),
            ("migrate", "Q", "Q", dict(ablation=dict(migrate=True))),
            (
                "all",
                "L0",
                "Q",
                dict(
                    fragments=dict(scan_limit=2),
                    ablation=dict(migrate=True, borrow=True, mode="auto"),
                ),
            ),
        ]
    folder = ROOT / ("tail" if tail else "regression")
    folder.mkdir(exist_ok=True)
    for label, base, variant, patch in pairs:
        a, b = [setup(ds, m, k, "prod", layers) for k in (base, variant)]
        if patch:
            b.set_runtime_schedule(patch)
        for (r, n), job in jobs.items():
            dest = folder / f"{w}-{r}-{n}-{seed}-{label}.json"
            if dest.exists():
                continue
            data = tensor(job["data"])
            A, _, args = bindings(a, data, job["layers"])
            B = bindings(b, data, job["layers"])[0]
            x, first = plan(a, n, args)
            y, second = plan(b, n, args)
            assert x == y
            for i, (f, g) in enumerate(zip(A, B, strict=True)):
                u = f()
                v = g()
                admit(a, data, u, ds, tensor(ds.state(i)))
                if m == "external":
                    assert torch.equal(u, v)
                else:
                    assert all(torch.equal(j, k) for j, k in zip(u, v, strict=True))
            before = clocks()
            times = abba(A, B)
            entry = dict(
                w=w,
                b=n,
                r=r,
                stamp=dict(stamp, seed=seed),
                label=label,
                arm=base,
                other=variant,
                patch=patch,
                layers=len(A),
                equal_work=True,
                first=first,
                second=second,
                before=before,
                after=clocks(),
                abba=times,
                kernels=[e.artifact.manifest["kernels"][0] for e in (a, b)],
            )
            dest.write_text(json.dumps(entry))
            print(w, seed, r, n, label, times[-1]["A"][1] / times[-1]["B"][1])
        del a, b, A, B
        torch.cuda.empty_cache()


def serial(*args, **kwargs):
    with build.lock:
        return original(*args, **kwargs)


def main():
    global original
    original = driver.export
    driver.export = serial
    build.schedule = schedule
    cases = [(w, m) for w in ["W1", "W2", "W3", "W4", "W5"] for m in ("internal", "external")]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(compile_one, cases))
    env.require_idle(0)
    stamp = env.stamp()
    assert not stamp["dirty"]
    stamp.update(uuid=str(torch.cuda.get_device_properties(0).uuid))
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        run("W1", "external", 7301, stamp)
        for w, m in cases:
            run(w, m, 919, stamp)


if __name__ == "__main__":
    main()
