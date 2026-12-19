"""Collect and reduce Jacquard device calibration from the probe executables."""

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import torch
from jacquard.spec import calibration_key, query_device
from jqbench.env import require_idle, stamp

from .production import control, dispatch, lease, pool, prologue, reconf, reduce, strategy, unit

BIN = Path("build/bench/probe")
REPS = 30
KIB = 1024


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


class Session:
    def __init__(self, device: int) -> None:
        self.index = device
        self.reps = REPS
        self.device = query_device(device)
        self.device["key"] = calibration_key(self.device)
        self.rows = []
        self.probes = {}

    def run(self, probe: str, grid: list[dict]) -> list[dict]:
        command = [str(BIN / probe), f"device={self.index}", "batch=1", f"reps={REPS}"]
        lines = [" ".join(f"{k}={v}" for k, v in point.items()) for point in grid]
        data = subprocess.check_output(command, input="\n".join(lines) + "\n", text=True)
        device, *results = map(json.loads, data.splitlines())
        self.probes[probe] = {"command": command, "device": device}
        for point, row in zip(grid, results, strict=True):
            if row["status"] != "ok":
                raise RuntimeError(f"{probe} {point}: {row}")
            self.rows.append({"probe": probe, "args": point, **row})
        return results


def table(axes: list[list], values: list[float]) -> dict:
    return {"axes": axes, "values": values}


def stream(s: Session) -> dict:
    pages = [8, 16, 32]
    inflight = list(range(32, 193, 32))
    active = [25, 50, 100]
    cases = [
        dict(variant="V0", k=1, kb=p, depth=b // p, percent=a)
        for p, b, a in product(pages, inflight, active)
    ]
    first = [dict(variant="V0", k=1, kb=16, depth=1, percent=0, first=1, hot=h) for h in (0, 1)]
    rows = s.run("p2_pages", cases + first)
    axes = [[p * KIB for p in pages], [b * KIB for b in inflight], [a / 100 for a in active]]
    return {
        "rate": table(axes, [r["per_sm"]["median"] for r in rows[:-2]]),
        "first_hbm": rows[-2]["first_ns"]["median"],
        "first_l2": rows[-1]["first_ns"]["median"],
    }


def sync(s: Session) -> dict:
    rows = s.run(
        "p6_signal",
        [
            {"q": 1, "sleep": 0},
            {"q": 2, "mode": 1, "cs": 2},
            {"q": 2, "mode": 0, "cs": 2},
        ],
    )
    return {
        key: row["ns"]["median"]
        for key, row in zip(("gpu", "cluster", "barrier"), rows, strict=True)
    }


def step(s: Session) -> dict:
    axes = [[1, 2], [8, 16, 32, 64, 128, 256]]
    result = {}
    for k in (1, 2):
        grid = [dict(s=states, n=n, inflight=k) for states, n in product(*axes)]
        rows = s.run("p10_step", grid)
        for key, field in (("ss", "page_ns"), ("fixed", "command_ns")):
            result[key if k == 1 else f"{key}_k{k}"] = table(
                axes, [row[field]["median"] for row in rows]
            )
    return result


def launch(s: Session) -> dict:
    config = dict(cs=2, coop=1, kb=200)
    gap, pdl = s.run(
        "p1_topology",
        [
            dict(test="launch", **config),
            dict(test="pdl", us=50, pct=50, mib=8, prior_kb=96, **config),
        ],
    )
    return {"gap": gap["gap_ns"]["median"], "pdl": pdl["start_end_ns"]["median"]}


def retention(s: Session) -> dict:
    import numpy as np

    sizes = [512, 4096, 16384]
    delays = [0, 5, 15, 35, 70, 120, 170, 200]
    policies = {"default": 0, "evict_last": 1, "evict_first": 2, "both": 3, "prefetch": 5}
    centers = np.array([0, 10, 25, 50, 100, 150, 200]) * 1000
    bounds = (centers[1:] + centers[:-1]) / 2
    cases = [
        dict(test="L1", mode=mode, kb=size, bg=1, reverse=1)
        for size, mode in product(sizes, [0, 1])
    ]
    cases += [
        dict(test="L1", mode=2, kb=size, bg=1, reverse=1, policy=p, us=delay)
        for p, size, delay in product(policies.values(), sizes, delays)
    ]
    rows = iter(s.run("p7_l2", cases))
    cut = {}
    for size in sizes:
        cold, hot = next(rows), next(rows)
        for baseline in (cold, hot):
            baseline.pop("samples")
        cut[size] = (cold["latency_ns"]["median"] + hot["latency_ns"]["median"]) / 2
    curves = {}
    s.probes["p7_l2"]["threshold_ns_per_kib"] = cut
    for policy in policies:
        values = []
        for size in sizes:
            hits = np.zeros((REPS, len(centers)))
            counts = np.zeros_like(hits)
            for _ in delays:
                row = next(rows)
                ages = np.reshape(row.pop("ages"), (REPS, -1))
                lat = np.reshape(row.pop("samples"), ages.shape)
                row["threshold_ns"] = cut[size]
                bins = np.searchsorted(bounds, ages)
                for i in range(len(centers)):
                    mask = (bins == i) & (ages <= 225000)
                    counts[:, i] += mask.sum(axis=1)
                    hits[:, i] += (mask & (lat < cut[size])).sum(axis=1)
            stats = []
            for i, age in enumerate(centers):
                valid = counts[:, i] > 0
                if valid.sum() < 20:
                    raise RuntimeError(f"{policy=} {size=} {age=} has {valid.sum()} repetitions")
                ratios = hits[valid, i] / counts[valid, i]
                p10, med, p90 = np.percentile(ratios, [10, 50, 90])
                values.append(med)
                stats.append(
                    dict(
                        age_ns=int(age),
                        reps=int(valid.sum()),
                        pages=int(counts[:, i].sum()),
                        median=med,
                        p10=p10,
                        p90=p90,
                    )
                )
            s.probes["p7_l2"].setdefault("bins", []).append(
                dict(policy=policy, kib=size, bins=stats)
            )
        curves[policy] = table([[size * KIB for size in sizes], centers.tolist()], values)
    for row in s.rows:
        row.pop("samples", None)
        row.pop("ages", None)
    return curves


GROUPS = {
    "pool": pool,
    "lease": lease,
    "strategy": strategy,
    "control": control,
    "reconf": reconf,
    "reduce": reduce,
    "unit": unit,
    "prologue": prologue,
    "dispatch": dispatch,
    "stream": stream,
    "sync": sync,
    "step": step,
    "retention": retention,
    "launch": launch,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--groups", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("reports/m5/experiments/E5/raw"))
    args = parser.parse_args()
    names = args.groups.split(",")
    if len(names) != len(set(names)) or set(names) - GROUPS.keys():
        parser.error(f"expected distinct groups from {list(GROUPS)}")
    torch.cuda.set_device(args.device)
    require_idle(args.device)
    meta = stamp()
    meta["utc"] = datetime.now(timezone.utc).isoformat()
    s = Session(args.device)
    out = args.out
    previous = json.loads(out.read_text()) if out.exists() else None
    if previous and (previous["schema"] != 4 or previous["device"]["key"] != s.device["key"]):
        parser.error(f"incompatible calibration {out} for {s.device['key']}")
    groups = previous["groups"] if previous else {}
    stamps = previous["stamps"] if previous else {}
    for name in names:
        stamps[name] = meta
        s.rows.clear()
        s.probes.clear()
        start = time.monotonic()
        groups[name] = GROUPS[name](s)
        path = args.results / f"calibration_{name}.json"
        write(
            path,
            {
                "stamp": meta,
                "device": s.device,
                "probes": s.probes,
                "rows": s.rows,
                "seconds": time.monotonic() - start,
                "group": groups[name],
            },
        )
        write(out, {"schema": 4, "device": s.device, "stamps": stamps, "groups": groups})
