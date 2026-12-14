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

BIN = Path("build/bench/probe")
REPS = 30
KIB = 1024


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


class Session:
    def __init__(self, device: int) -> None:
        self.index = device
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
            *[
                {"q": 3, "layout": 0, "acquire": 0, "claim": 1, "m": n}
                for n in (1, s.device["num_sms"])
            ],
        ],
    )
    return {
        key: row["ns" if i < 3 else "ns_op"]["median"]
        for i, (key, row) in enumerate(
            zip(("gpu", "cluster", "barrier", "claim", "contended"), rows, strict=True)
        )
    }


def step(s: Session) -> dict:
    axes = [[1, 2], [8, 16, 32, 64, 128, 256]]
    rows = s.run("p10_step", [dict(s=states, n=n) for states, n in product(*axes)])
    return {"ss": table(axes, [row["page_ns"]["median"] for row in rows])}


def dispatch(s: Session) -> dict:
    counts = [1, 2, 4, 8, 16]
    cases = [dict(handlers=n, run=r) for n, r in product(counts, [1, 4, 16])]
    rows = s.run("p11_dispatch", cases)
    listing = subprocess.check_output(["cuobjdump", "-sass", str(BIN / "p11_dispatch")], text=True)
    size = {}
    for body in listing.split("Function : ")[1:]:
        if match := re.search(r"dispatchILi(\d+)ELb1E", body.splitlines()[0]):
            size[int(match[1])] = 16 * len(re.findall(r"/\*[\da-f]+\*/", body))
    samples = {}
    for case, row in zip(cases, rows, strict=True):
        n = case["handlers"]
        row["sass_bytes"] = size[n]
        samples.setdefault(n, []).append(row["cycles"]["median"])
    cost = {n: median(values) for n, values in samples.items()}
    crossing = next((n for n in counts[1:] if cost[n] > cost[1] * 1.2), None)
    # A censored measurement gives a lower bound, never an extrapolated budget.
    bound = size[crossing or counts[-1]]
    s.probes["p11_dispatch"]["crossing"] = crossing
    return {
        "cycles": cost[1],
        "budget_bytes": bound,
        "handler_bytes": (size[counts[-1]] - size[1]) / (counts[-1] - 1),
    }


GROUPS = {"stream": stream, "sync": sync, "step": step, "dispatch": dispatch}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--groups", required=True)
    parser.add_argument("--out", type=Path, required=True)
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
    if previous and (previous["schema"] != 1 or previous["device"]["key"] != s.device["key"]):
        parser.error(f"incompatible calibration {out} for {s.device['key']}")
    groups = previous["groups"] if previous else {}
    for name in names:
        s.rows.clear()
        s.probes.clear()
        start = time.monotonic()
        groups[name] = GROUPS[name](s)
        path = Path("reports/m3/results") / f"calibration_{name}.json"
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
    write(out, {"schema": 1, "device": s.device, "stamp": meta, "groups": groups})
