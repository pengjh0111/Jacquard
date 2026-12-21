"""Collect and reduce Jacquard device calibration from the probe executables."""

import argparse
import json
import re
import subprocess
import time
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from statistics import median

import torch
from jacquard.spec import calibration_key, query_device
from jqbench.env import require_idle, stamp

from .fragment import reduce_grid
from .production import control, dispatch, feed, gather, lease, prologue, reconf, reduce, strategy

BIN = Path("build/bench/probe")
REPS = 30
KIB = 1024


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")


class Session:
    def __init__(self, device: int, profile: Path) -> None:
        self.profile = str(profile.resolve())
        self.index = device
        self.reps = REPS
        self.device = query_device(device)
        self.device["key"] = calibration_key(self.device)
        self.rows = []
        self.probes = {}

    def run(self, probe: str, grid: list[dict], *, sparse=False) -> list[dict]:
        command = [str(BIN / probe), f"device={self.index}", "batch=1", f"reps={REPS}"]
        lines = [" ".join(f"{k}={v}" for k, v in point.items()) for point in grid]
        data = subprocess.check_output(command, input="\n".join(lines) + "\n", text=True)
        device, *results = map(json.loads, data.splitlines())
        self.probes[probe] = {"command": command, "device": device}
        for point, row in zip(grid, results, strict=True):
            if row["status"] != "ok" and not (
                sparse and row["status"] in ("infeasible", "register_budget")
            ):
                raise RuntimeError(f"{probe} {point}: {row}")
            self.rows.append({"probe": probe, "args": point, **row})
        return results


def table(axes: list[list], values: list[float]) -> dict:
    return {"axes": axes, "values": values}


def stream(s: Session) -> dict:
    sms = s.device["num_sms"]
    active = sorted({1, sms // 8, sms // 4, sms // 2, 3 * sms // 4, sms} - {0})
    result = {}
    for k in (64, 128, 256):
        size = k * 64 * 2
        depth = range(1, 1 + s.device["smem_per_block_optin"] // (size + 8))
        rows = s.run(
            "p15_service", [dict(k=k, depth=d, active=a) for d, a in product(depth, active)]
        )
        result[f"rate_{k}"] = table(
            [[size * d for d in depth], [a / sms for a in active]], [r["rate"] for r in rows]
        )
    return result


def fragment(s: Session) -> dict:
    cases = []
    sms = s.device["num_sms"]
    for line in Path("bench/probe/fragment_grid.inc").read_text().splitlines():
        n, states, k, d, token, pair = map(int, re.findall(r"\d+", line))
        for active, delegate, source, pre in product(
            (1, sms), (0, 1), range(3), sorted({0, 1, d // 2, d})
        ):
            if source == 2 and pre:
                continue
            cases.append(
                dict(
                    n=n,
                    s=states,
                    k=k,
                    depth=d,
                    token=token,
                    pair=pair,
                    active=active,
                    delegate=delegate,
                    source=source,
                    pre=pre,
                )
            )
    rows = s.run("p14_fragments", cases, sparse=True)
    return reduce_grid([args | row for args, row in zip(cases, rows, strict=True)], sms)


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
    result = {}
    for family, widths, states in (
        ("row", [8, 16, 32, 64], [1, 2]),
        ("token", [128, 192, 256], [1]),
    ):
        axes = [states, widths, [64, 128, 256], [1, 2]]
        cases = [dict(s=st, n=n, page=k, inflight=i) for st, n, k, i in product(*axes)]
        rows = s.run("p10_step", cases)
        for name, key in (("page", "page_ns"), ("fixed", "command_ns")):
            result[f"{family}_{name}"] = table(axes, [r[key]["median"] for r in rows])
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


def concurrency(s: Session) -> dict:
    command = [str(BIN / "p16_sources"), "sources", str(s.index), str(s.reps)]
    device, *rows = map(json.loads, subprocess.check_output(command, text=True).splitlines())
    s.probes["p16_sources"] = {"command": command, "device": device}
    s.rows.extend(rows)
    lookup = {
        (r["sm"], r["depth"], r["rival"] + 1): median(r["page_ns"])
        for r in rows
        if r["source"] == 0 and r["act"] and r["mma"] and r["rival"] < 2
    }
    sms = sorted({k[0] for k in lookup})
    if not sms or sms[-1] != s.device["num_sms"]:
        raise RuntimeError("p16 missing full-device service")
    return {
        "joint": table(
            [[a / sms[-1] for a in sms], [1, 2]], [lookup[a, 2, f] for a, f in product(sms, [1, 2])]
        )
    }


def tail(s: Session) -> dict:
    sms = s.device["num_sms"]
    axes = [[1, sms], [1, 2, 4, 8, 16, 32, 64], [1, 2, 4, 6, 8, 16, 32], [64, 128]]
    result = {}
    for winner, name in enumerate(("arrival", "final")):
        points = [dict(active=a, n=n, k=k, width=w, winner=winner) for a, n, k, w in product(*axes)]
        rows = s.run("p19_tail", points)
        result[name] = table(axes, [median(row["ns"]) for row in rows])
    return result


def exit_cost(s: Session) -> dict:
    axes = [[1, s.device["num_sms"]], [256, 4096, 65536, 1048576, 4194304]]
    points = [dict(active=a, counters=n) for a, n in product(*axes)]
    rows = s.run("p19_tail", points)
    return {"departure": table(axes, [median(row["ns"]) for row in rows])}


GROUPS = {
    "concurrency": concurrency,
    "tail": tail,
    "exit": exit_cost,
    "fragment": fragment,
    "lease": lease,
    "strategy": strategy,
    "control": control,
    "reconf": reconf,
    "reduce": reduce,
    "gather": gather,
    "feed": feed,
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
    parser.add_argument("--results", type=Path, default=None)
    args = parser.parse_args()
    args.results = args.results or args.out.parent / "raw"
    names = args.groups.split(",")
    if len(names) != len(set(names)) or set(names) - GROUPS.keys():
        parser.error(f"expected distinct groups from {list(GROUPS)}")
    torch.cuda.set_device(args.device)
    require_idle(args.device)
    meta = stamp()
    meta["utc"] = datetime.now(timezone.utc).isoformat()
    s = Session(args.device, args.out)
    out = args.out
    previous = json.loads(out.read_text()) if out.exists() else None
    if previous and (previous["schema"] != 6 or previous["device"]["key"] != s.device["key"]):
        parser.error(f"incompatible calibration {out} for {s.device['key']}")
    groups = previous["groups"] if previous else {}
    stamps = previous["stamps"] if previous else {}
    # Opening and dispatch only depend on the independent probe groups.
    names.sort(key=lambda name: name in ("dispatch", "prologue"))
    for name in names:
        print(f"Measuring {name}", flush=True)
        s.rows.clear()
        s.probes.clear()
        start = time.monotonic()
        groups[name] = GROUPS[name](s)
        units = {
            "stream": "B/ns/SM",
            "retention": "fraction",
            "dispatch": "sass bytes, entry_ns ns",
            "fragment": "ns/page",
            "concurrency": "ns/page/SM",
        }
        stamps[name] = dict(
            meta,
            uuid=str(torch.cuda.get_device_properties(args.device).uuid),
            repetitions=s.reps,
            source=sorted(s.probes) or ["production"],
            units=units.get(name, "ns"),
            interpolation="exact" if name == "fragment" else "multilinear within axes",
            outside="reject",
            dispersion=f"calibration_{name}.json",
        )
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
        write(out, {"schema": 6, "device": s.device, "stamps": stamps, "groups": groups})
