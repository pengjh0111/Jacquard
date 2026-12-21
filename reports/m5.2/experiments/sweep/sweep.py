"""Predeclare a bounded executable menu and measure each admissible alternative."""

import gzip
import json
import os
import sys
from pathlib import Path

import torch
from collect import ROOT, Dataset, abba, bindings, env, setup, tensor, timestamps
from measure_core import admit

import build


def plan(w, m, n):
    if n == "L0":
        return {}
    if n.startswith(("gemv", "mma")):
        form = n.rstrip("0123456789")
        return {"compile": {"route": [dict(end=1024, form=form, splits=int(n[len(form) :]))]}}
    if n.startswith("parts"):
        return {"compile": {"kernel": {"max_parts": int(n[-1])}}}
    if n == "single":
        return {"compile": {"fragments": {"capacity": 1}}}
    if n == "mixed":
        return {"compile": {"kernel": {"warpgroups": 3}}}
    if n == "wide":
        return {
            "compile": dict(
                kernel=dict(warpgroups=2),
                fragments=dict(capacity=1),
                pool=dict(window=2, page_k=[64, 64]),
                variants=[
                    dict(family="row", N=k, S=i)
                    for k, i in ((8, 1), (8, 2), (16, 1), (32, 1), (64, 1))
                ],
            )
        }
    if n in ("pair", "pair32", "pairwide"):
        s = build.load(build.path(w, m, "wide")).schedule
        c = s["compile"]
        width = 128 if n != "pair32" else 64
        if n == "pair":
            c["variants"].append(dict(family="row", N=width, S=1))
            c["entries"][0]["widths"].append(width)
        c["variants"].append(dict(family="share_weight", N=width // 2, S=1))
        added = 2 if n == "pair" else 1
        c["modes"].append(dict(c["modes"][0], executors=["pair", "pair"]))
        t = s["runtime"]["tables"]
        for k in ("merge_cost", "chain_fixed", "page_cost"):
            t[k].extend(t[k][-2:] * added)
        t["mode"].extend([0] * added)
        t["feed"].extend(["self"] * added)
        for mode in c["modes"]:
            mode["activation_bytes"] = mode["slots"] * width * 64 * 2
        t["strategy"] = [
            dict(
                end=1024,
                S=1,
                width=width,
                kind="stream",
                resident_width=8,
                outer_width=8,
                sharing="weight",
            )
        ]
        return s
    raise ValueError(n)


def jobs():
    if not os.environ.get("JQ_TILES_ONLY"):
        for w in ("W1", "W5"):
            for b in (1, 16, 256, 1024):
                for route in ("uniform", "zipf:1.2"):
                    for layout in ("L0", "parts3", "parts4"):
                        for minimum in (1, 2, 4, 7, 14):
                            yield w, "external", layout, b, route, minimum
        for w in ("W1", "W2", "W5"):
            for form in ("gemv", "mma"):
                for splits in (1, 2, 4, 8, 16):
                    for b in (1, 4, 16, 64, 256, 1024):
                        yield w, "internal", form + str(splits), b, "natural", 0
    for w in ("W1", "W2", "W4"):
        for route in ("hot:8",) if w == "W1" else ("natural", "uniform"):
            for b in (256, 512, 1024):
                for layout in (
                    os.environ["JQ_TILES_ONLY"].split(",")
                    if os.environ.get("JQ_TILES_ONLY")
                    else ("wide", "pair", "single", "mixed", "pair32")
                ):
                    yield w, "internal" if route == "natural" else "external", layout, b, route, 0


def make():
    from concurrent.futures import ThreadPoolExecutor

    build.schedule = plan
    export = build.driver.export

    def serial(*args, **kw):
        with build.lock:
            return export(*args, **kw)

    build.driver.export = serial
    shapes = {(w, m, k, "prod") for w, m, n, *_ in jobs() for k in (n, "L0")}
    with ThreadPoolExecutor(7) as pool:
        for pair in (False, True):
            list(
                pool.map(build.build, sorted(x for x in shapes if x[2].startswith("pair") == pair))
            )


def measure(stamp):
    for w, m, n in sorted({j[:3] for j in jobs()}):
        p = build.path(w, m, n)
        if not (p / "OK").exists():
            yield dict(stamp=stamp, w=w, mode=m, name=n, error=(p / "error").read_text()[-1400:])
            continue
        ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
        trials = [
            (b, r, k, ds.job(b, r)[0])
            for a, t, item, b, r, k in jobs()
            if (w, m, n) == (a, t, item)
        ]
        count = max(j["layers"] for _, _, _, j in trials)
        a = setup(ds, m, "L0", "prod", count)
        c = setup(ds, m, n, "prod", count)
        state = tensor(ds.state(0))
        for b, route, k, job in trials:
            if k:
                c.set_runtime_schedule({"lease": {"min_per_worker": k}})
            data = tensor(job["data"])
            A = bindings(a, data, job["layers"])[0]
            B, _, args = bindings(c, data, job["layers"])
            y = B[0]()
            ref, err = admit(c, data, y, ds, state)
            repeat = B[0]()
            assert torch.equal(ref, repeat[0] if m == "internal" else repeat)
            other = A[0]()
            base = other[0] if m == "internal" else other
            plan = c.dump_plan(b, args)
            leases = plan["leases"]
            assert all(
                item["issues"] == 1 and item["end_ns"] >= item["issue_ns"] for item in leases
            )
            sample = dict(
                stamp=stamp,
                w=w,
                mode=m,
                name=n,
                b=b,
                route=route,
                minimum=k,
                max_error=err,
                bitwise=torch.equal(ref, base),
                leases=len(leases),
                parts=max(item["first_parts"] for item in leases),
                moves=len(plan["migrations"]),
                resources=c.artifact.manifest["kernels"][0]["resources"],
                schedule=c.artifact.schedule,
                runs=abba(A, B),
            )
            if m == "internal":
                t = timestamps(c, args)
                sample.update(
                    milestones=t,
                    changed_ids=int((other[1] != y[1]).sum()),
                    choices=other[1].numel(),
                    max_weight_error=float((other[2] - y[2]).abs().max()),
                )
            print(w, m, n, b, route, k, sample["runs"][-1]["B"][1], flush=True)
            yield sample
        del a, c, A, B
        torch.cuda.empty_cache()


if __name__ == "__main__":
    env.require_idle(0)
    if sys.argv[1] == "build":
        make()
    else:
        stamp = env.stamp()
        assert not stamp["dirty"]
        stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
        if os.environ.get("JQ_TILES_ONLY") == "pairwide":
            stamp["patch"] = "experiments/pair/paired.patch"
        with (
            torch.no_grad(),
            torch.cuda.stream(torch.cuda.Stream()),
            gzip.open(
                ROOT / (os.getenv("JQ_TILES_ONLY", "grid") + ".jsonl.gz"),
                "wt",
            ) as f,
        ):
            for r in measure(stamp):
                print(json.dumps(r), file=f, flush=True)
