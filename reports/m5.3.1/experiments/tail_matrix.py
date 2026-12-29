"""Freeze the historical numerator, independent interventions and native comparisons."""

import gzip
import itertools
import math
from pathlib import Path

from archive import strict
from evidence import require
from matrix import RELEASE, ROUTES, TAIL, WORKLOADS

PRIOR = Path(__file__).resolve().parents[2] / "m5.3/results/release.jsonl.gz"


def historical() -> dict:
    times = {}
    with gzip.open(PRIOR) as source:
        for line in source:
            record = strict(line)
            require(
                record["seed"] == 7301
                and not record["stamp"]["dirty"]
                and record["stamp"]["commit"] == "20b3dfd7905f2ccedc4afd38d9ecb53889ddd622",
                "A1 release provenance",
            )
            for row in record["rows"]:
                key = record["workload"], row["dist"], row["b"]
                values = row["attempts"][-1]["results"]
                require(key not in times, "duplicate A1 key")
                times[key] = tuple(values[m]["median"] for m in ("jq-original", "jq-default"))
                require(all(v > 0 and math.isfinite(v) for v in times[key]), "A1 release timing")
    require(times.keys() == set(RELEASE), "A1 release population")
    return {k: times[k] for k in RELEASE if times[k][1] > 1.03 * times[k][0]}


def populations() -> dict:
    old = historical()
    require(len(old) == 52 and len(set(old) - set(TAIL)) == 12, "A1 regression population")
    ranked = tuple(sorted(old, key=lambda k: old[k][0] / old[k][1]))
    top = (("W3", "hot:8", 1024), ("W2", "hot:8", 1024), ("W3", "zipf:1.2", 128))
    require(ranked[:3] == top, "historical priority keys")
    full = tuple(dict.fromkeys((*ranked, *TAIL)))
    return {
        "priority": top,
        "history": full,
        "actions": tuple(itertools.product(WORKLOADS, ROUTES, [1024])),
        "tails": full,
    }


def study_groups(name: str) -> tuple:
    if name == "followup":
        return ("native", *study_groups("tails"))
    if name == "priority":
        return ("native", "selection", "migration")
    if name == "history":
        return ("native",)
    if name == "actions":
        return (
            "selection",
            "migration",
            "borrowing",
            "scanning",
            "modes",
            "direct-reserve",
            "queue-reserve",
            "joint",
        )
    if name == "tails":
        return ("selection", "migration", "direct-reserve", "queue-reserve", "joint")
    raise ValueError(f"unknown intervention suite {name}")
