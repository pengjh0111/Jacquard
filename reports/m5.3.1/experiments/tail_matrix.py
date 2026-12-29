"""Freeze the historical numerator, independent interventions and native comparisons."""

import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

from archive import strict
from evidence import require
from matrix import R52, RELEASE, ROUTES, TAIL, WORKLOADS

PRIOR = Path(__file__).resolve().parents[2] / "m5.3/results/release.jsonl.gz"


A1_CODE = "20b3dfd7905f2ccedc4afd38d9ecb53889ddd622"


def native_rows():
    seen = set()
    with gzip.open(PRIOR) as source:
        for line in source:
            record = strict(line)
            require(
                record["seed"] == 7301
                and not record["stamp"]["dirty"]
                and record["stamp"]["commit"] == A1_CODE,
                "A1 release provenance",
            )
            for row in record["rows"]:
                key = record["workload"], row["dist"], row["b"]
                require(key not in seen, "duplicate A1 key")
                seen.add(key)
                attempts = row["attempts"]
                require(len(attempts) == 1 + bool(attempts[0]["drift"]), "A1 retry count")
                values = attempts[-1]["results"]
                times = tuple(values[m]["median"] for m in ("jq-original", "jq-default"))
                require(all(v > 0 and math.isfinite(v) for v in times), "A1 release timing")
                yield (
                    key,
                    times,
                    record["stamp"]["uuid"],
                    row["layers"],
                    bool({"jq-original", "jq-default"}.intersection(attempts[-1]["drift"])),
                )
    require(seen == set(RELEASE), "A1 release population")


def native_times() -> dict:
    return {key: times for key, times, *_ in native_rows()}


def rotated_inputs() -> dict:
    """Read historical tensor group and per-layer unit-domain observations."""
    review = PRIOR.parent / "review"

    def source(row, sha):
        stamp = row["stamp"]
        require(
            stamp["commit"] == sha and stamp["dirty"] is False and stamp["seed"] == 7301,
            "A1 review provenance",
        )

    def domains(label, sha):
        records = {}
        with gzip.open(review / f"cuts-{label}.jsonl.gz") as f:
            for line in f:
                doc = strict(line)
                source(doc, sha)
                key = doc["w"], doc["r"], doc["b"]
                require(
                    key not in records and len(doc["domains"]) == doc["layers"],
                    "A1 rotation identity",
                )
                records[key] = doc["stamp"]["uuid"], [row["domain"] for row in doc["domains"]]
        require(set(records) == set(RELEASE), "A1 rotation coverage")
        return records

    before = domains("base", R52)
    after = domains("final", A1_CODE)
    inputs = strict(gzip.decompress((review / "inputs.json.gz").read_bytes()))
    source(inputs, A1_CODE)
    rows = {}
    for key, (a, b), uuid, layers, drift in native_rows():
        w, r, n = key
        u, x = before[key]
        v, y = after[key]
        require(u == v == uuid and len(x) == len(y) == layers, "A1 rotation device or size")
        changed = sum(i != j for i, j in zip(x, y, strict=True))
        identity = json.dumps(inputs["hashes"][f"{w}/7301/{n}_{r}.pt"], sort_keys=True)
        group = hashlib.sha256((w + "|" + identity).encode()).hexdigest()
        rows[key] = dict(
            layers=layers,
            changed_domain_layers=changed,
            r52_us=a,
            r53_us=b,
            regression_pct=100 * (b / a - 1),
            jq_drift=drift,
            review_input_group=group,
        )
    return rows


def historical() -> dict:
    times = native_times()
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
