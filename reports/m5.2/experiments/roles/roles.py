"""Repeated, same-executable warp-claim and transfer contrasts."""

import gzip
import json
import os
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
import torch
from collect import ROOT, Dataset, bindings, env, setup, summary, tensor, time_calls
from compare.run import clocks
from measure_core import admit

cases = ["11", "01", "00", "10"]


def change(engine, case):
    engine.set_runtime_schedule({"ablation": {"borrow": case[0] == "1", "migrate": case[1] == "1"}})


def capture(tr, calls, case, ref):
    change(tr, case)
    out = calls[0]()
    assert torch.equal(out[0] if isinstance(out, tuple) else out, ref)
    events = tr.read_trace()
    data = summary(events, tr)
    short = events[np.isin(events["kind"], (6, 7))]
    data["extra"] = int((short["warp"] % 4 != 0).sum())
    data["migrations"] = int((events["kind"] == 15).sum())
    data["kinds"] = {}
    for k in (4, 5, 6, 7):
        e = events[events["kind"] == k]
        data["kinds"][str(k)] = [len(e), int((e["executors"] * e["cycles"].astype("i8")).sum())]
    roles = Counter()
    for e in events[np.isin(events["kind"], (4, 5, 6, 7))]:
        for i in range(e["executors"]):
            key = (int(e["sm"]), int(e["warp"]) + i)
            roles[key] |= 1 << (int(e["kind"]) - 4)
    data["role_masks"] = dict(Counter(roles.values()))
    data["multi"] = sum(m.bit_count() > 1 for m in roles.values())
    if case[1] == "0":
        assert not data["migrations"]
    return data


def trial(p, calls, states):
    attempts = []
    for _ in range(2):
        samples = {c: [] for c in cases}
        before = clocks()
        for c in states + states[::-1]:
            change(p, c)
            samples[c].append(time_calls(calls * 2, raw=True)["samples_us"])
        result = {}
        for c, (a, b) in samples.items():
            result[c] = dict(
                us=np.percentile(a + b, [10, 50, 90]).tolist(),
                arms=[median(a), median(b)],
                drift=abs(median(a) / median(b) - 1),
            )
        attempts.append(dict(before=before, after=clocks(), result=result))
        if all(v["drift"] <= 0.03 for v in result.values()):
            break
    return attempts


def measure(ds, mode, rows, stamp):
    jobs = [(r, ds.job(r["b"], r["route"])[0]) for r in rows]
    count = max(job["layers"] for _, job in jobs)
    prod = setup(ds, mode, "L0", "prod", count)
    trace = setup(ds, mode, "L0", "trace", 1)
    assert prod.runtime_schedule()["phi"] == 0
    for i, (row, job) in enumerate(jobs):
        dst = ROOT / "roles" / f"{row['w']}-{row['route']}-{row['b']}.json"
        if dst.exists():
            continue
        data = tensor(job["data"])
        calls = bindings(prod, data, job["layers"])[0]
        diagnostic = bindings(trace, data, 1)[0]
        observations = {}
        for c in cases:
            change(prod, c)
            raw = calls[0]()
            if c == "11":
                ref, error = admit(prod, data, raw, ds, tensor(ds.state(0)))
            assert torch.equal(raw[0] if isinstance(raw, tuple) else raw, ref)
            observations[c] = capture(trace, diagnostic, c, ref)
        attempts = trial(prod, calls, cases[i % 4 :] + cases[: i % 4])
        result = dict(
            stamp=stamp,
            w=ds.key,
            b=row["b"],
            route=row["route"],
            layers=len(calls),
            attempts=attempts,
            error=error,
            traces=observations,
            frames=prod.artifact.schedule["compile"]["fragments"]["capacity"],
        )
        dst.write_text(json.dumps(result, allow_nan=False))
        print(dst.name, [round(v["us"][1], 2) for v in attempts[-1]["result"].values()], flush=True)


if __name__ == "__main__":
    env.require_idle(0)
    stamp = env.stamp()
    assert not stamp["dirty"]
    stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
    (ROOT / "roles").mkdir(exist_ok=True)
    with gzip.open(ROOT / "core.jsonl.gz", "rt") as f:
        rows = [r for r in map(json.loads, f) if r["w"] in ("W1", "W5", "W4")]
    assert all(
        r["stamp"]["commit"] == stamp["commit"] and r["stamp"]["uuid"] == stamp["uuid"]
        for r in rows
    )
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        for w in ("W1", "W5", "W4"):
            for mode in ("internal", "external"):
                points = [
                    r
                    for r in rows
                    if r["w"] == w and (mode == "internal") == (r["route"] == "natural")
                ]
                measure(Dataset(w, Path(os.environ["JQ_CACHE"]), 919), mode, points, stamp)
                torch.cuda.empty_cache()
    with gzip.open(ROOT / "roles.jsonl.gz", "wt") as f:
        for p in sorted((ROOT / "roles").glob("*.json")):
            print(p.read_text(), file=f)
