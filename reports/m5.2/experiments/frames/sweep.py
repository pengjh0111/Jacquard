"""Cross frame capacity with bounded borrowing and migration on a fixed plan."""

import gzip
import json
import os
import sys
from pathlib import Path

import torch
from collect import ROOT, Dataset, bindings, env, setup, tensor
from compare.run import clocks
from measure_core import admit
from roles import cases, change, time_calls

import build


def one(w, m, n, source="L0"):
    s = build.load(build.path(w, m, source)).schedule
    s["compile"]["fragments"].update(capacity=1, scan_limit=1)
    r = s["runtime"]
    r["mode_lookahead"] = 1
    r["fragments"]["scan_limit"] = 1
    r["pool"]["preissue"]["fragments"] = 1
    return s


def measure(ds, mode, points, stamp):
    jobs = [ds.job(r["b"], r["route"])[0] for r in points]
    layers = max(j["layers"] for j in jobs)
    pair = {i: setup(ds, mode, layout, "prod", layers) for i, layout in [(1, "single"), (2, "L0")]}
    assert pair[1].runtime_schedule()["tables"] == pair[2].runtime_schedule()["tables"]
    for i, (point, job) in enumerate(zip(points, jobs, strict=True)):
        dst = ROOT / "frames" / f"{ds.key}-{point['route']}-{point['b']}.json"
        if dst.exists():
            continue
        data = tensor(job["data"])
        calls = {n: bindings(e, data, job["layers"])[0] for n, e in pair.items()}
        first = calls[2][0]()
        ref, err = admit(pair[2], data, first, ds, tensor(ds.state(0)))
        results = {}
        for case in cases:
            for n, e in pair.items():
                change(e, case)
                y = calls[n][0]()
                assert torch.equal(y[0] if mode == "internal" else y, ref)
            order = [1, 2] if i % 2 else [2, 1]
            attempts = []
            for _repeat in range(2):
                before = clocks()
                arms = {1: [], 2: []}
                for n in order + order[::-1]:
                    v = time_calls(calls[n] * 2)
                    arms[n].append([v["p10"], v["median"], v["p90"]])
                drift = max(abs(a[1] / b[1] - 1) for a, b in arms.values())
                attempts.append(dict(before=before, after=clocks(), arms=arms, drift=drift))
                if drift <= 0.03:
                    break
            results[case] = attempts
        dst.write_text(
            json.dumps(
                dict(
                    stamp=stamp,
                    w=ds.key,
                    b=point["b"],
                    route=point["route"],
                    layers=job["layers"],
                    error=err,
                    results=results,
                    resources={
                        i: e.artifact.manifest["kernels"][0]["resources"] for i, e in pair.items()
                    },
                )
            )
        )
        print(dst.name, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        build.schedule = one
        build.main()
    else:
        env.require_idle(0)
        stamp = env.stamp()
        stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
        (ROOT / "frames").mkdir(exist_ok=True)
        with gzip.open(ROOT / "core.jsonl.gz", "rt") as f:
            rows = [r for r in map(json.loads, f) if r["w"] in ("W1", "W5", "W4")]
        assert not stamp["dirty"] and all(r["stamp"]["commit"] == stamp["commit"] for r in rows)
        with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
            for w in ("W1", "W5", "W4"):
                for mode in ("internal", "external"):
                    measure(
                        Dataset(w, Path(os.environ["JQ_CACHE"]), 919),
                        mode,
                        [
                            r
                            for r in rows
                            if r["w"] == w and (mode == "internal") == (r["route"] == "natural")
                        ],
                        stamp,
                    )
                    torch.cuda.empty_cache()
        with gzip.open(ROOT / "frames.jsonl.gz", "wt") as f:
            for p in sorted((ROOT / "frames").glob("*.json")):
                print(p.read_text(), file=f)
