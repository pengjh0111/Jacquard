"""Read the device lease log and verify coverage without computing a schedule."""

from collections import Counter, defaultdict
from typing import Any

import numpy as np

FIELDS = (
    "id owner executor projection expert block begin end rows pages count offset "
    "cost width issue_ns end_ns start_ns first_parts last_parts publish_ns issues states "
    "strategy switch_ns mode transfer_ns source destination late_ns early_ns transfer_kind "
    "done_cost completed issued idle"
).split()


def decode(snapshot: np.ndarray, manifest: dict) -> dict[str, Any]:
    words = snapshot.view("<u8")
    header = manifest["plan_header_words"]
    if manifest["lease_words"] != len(FIELDS) or len(words) != header + int(words[0]) * len(FIELDS):
        raise ValueError("lease log disagrees with compiled layout")
    rows = words[header:].reshape(-1, len(FIELDS))
    kernel = manifest["kernels"][0]
    leases = [dict(zip(FIELDS, row, strict=True)) for row in rows.tolist()]
    return {
        "generation": int(words[1]),
        "forecasts": [
            dict(bootstrap_ns=a, predicted_end_ns=b)
            for a, b in words[2:header].reshape(-1, 2).tolist()
        ],
        "leases": leases,
        "progress": [{k: r[k] for k in ["executor", "end_ns", *FIELDS[31:]]} for r in leases],
        "mode_changes": [
            {k: r[k] for k in ["executor", "switch_ns", "mode", "id"]}
            for r in leases
            if r["switch_ns"]
        ],
        "migrations": sorted(
            [{k: r[k] for k in ["id", *FIELDS[25:31]]} for r in leases if r["transfer_kind"]],
            key=lambda r: r["transfer_ns"],
        ),
        "inbox_capacity": kernel["inbox_capacity"],
        "layer": manifest["layer"],
        "page_k": manifest["page_k"],
        "workers": kernel["workers"],
    }


def require(condition: bool, problem: str, key: object) -> None:
    if not condition:
        raise ValueError(f"plancheck {problem} at {key}")


def check(plan: dict[str, Any]) -> None:
    layer = plan["layer"]
    shared = layer["experts"]
    counts = Counter(e for token in plan["ids"] for e in token if e >= 0)
    require(all(e < shared for e in counts), "invalid expert", counts)
    if layer["shared_intermediate"] and plan["ids"]:
        counts[shared] = len(plan["ids"])
    issued = defaultdict(int)
    published = defaultdict(int)
    groups = defaultdict(list)
    previous = None
    received = Counter()
    costs = Counter()
    for i, lease in enumerate(plan["leases"]):
        e, p, b = lease["expert"], lease["projection"], lease["block"]
        key = (e != shared, p, e, b, lease["begin"])
        require(lease["id"] == i and lease["issues"] == 1, "missing or duplicate execution", i)
        require(e in counts and p in (0, 1), "unknown work", key)
        require(previous is None or key > previous, "key order", key)
        previous = key
        worker = lease["executor"]
        workers = plan["workers"]
        require(0 <= worker < workers, "invalid executor", key)
        costs[lease["owner"]] += lease["cost"]
        kind = lease["transfer_kind"]
        if kind:
            require(
                kind in (1, 2)
                and lease["owner"] == lease["source"]
                and worker == lease["destination"] != lease["source"],
                "transfer endpoints",
                key,
            )
            require(0 < lease["transfer_ns"] <= lease["issue_ns"], "transfer after issue", key)
            if kind == 1:
                require(
                    lease["source"] < workers and lease["late_ns"] >= lease["early_ns"],
                    "invalid migration",
                    key,
                )
            else:
                require(lease["source"] == workers, "pool ownership", key)
            received[worker] += 1
            require(received[worker] <= plan["inbox_capacity"], "inbox overflow", worker)
        else:
            require(lease["owner"] == worker, "ownership", key)
        require(0 < lease["issue_ns"] <= lease["start_ns"] <= lease["end_ns"], "lifetime", key)
        require(issued[worker] <= lease["issue_ns"], "P1 issue order", key)
        issued[worker] = lease["issue_ns"]
        if p:
            require(0 < published[e, b] <= lease["start_ns"], "hidden dependency", key)
        else:
            published[e, b] = max(published[e, b], lease["publish_ns"])
        groups[e, p, b].append(lease)
    require(len(plan["forecasts"]) == plan["workers"], "forecast count", plan["workers"])
    for i, f in enumerate(plan["forecasts"]):
        require(f["predicted_end_ns"] - f["bootstrap_ns"] == costs[i], "bootstrap cost", i)
    covered = Counter()
    geometry = {}
    for (e, p, b), leases in groups.items():
        inner = layer["shared_intermediate"] if e == shared else layer["intermediate"]
        rows = (layer["hidden"] if p else 2 * inner) // 64
        pages = (inner if p else layer["hidden"]) // plan["page_k"]
        first = leases[0]
        n, count, states = first["width"], first["count"], first["states"]
        require(n > 0 and states in (1, 2) and rows % states == 0, "tile shape", first["id"])
        require(b * n == covered[e, p] and 0 < count <= n, "token gap or overlap", first["id"])
        shape = n, count, first["offset"]
        require(geometry.setdefault((e, b), shape) == shape, "projection mismatch", first["id"])
        covered[e, p] += count
        cursor = 0
        parts = Counter()
        targets = {}
        for lease in leases:
            i = lease["id"]
            require(
                (lease["width"], lease["count"], lease["offset"]) == shape,
                "token block mismatch",
                i,
            )
            require(
                lease["pages"] == pages
                and lease["rows"] * lease["states"] == rows
                and lease["states"] == states,
                "matrix extent",
                i,
            )
            require(
                lease["begin"] == cursor < lease["end"] and lease["cost"] > 0,
                "page gap or overlap",
                i,
            )
            cursor = lease["end"]
            a, z = lease["begin"] // pages, (cursor - 1) // pages
            for r in range(a, z + 1):
                parts[r] += 1
            for r, t in ((a, lease["first_parts"]), (z, lease["last_parts"])):
                require(targets.setdefault(r, t) == t, "inconsistent cut target", i)
        require(cursor == rows // states * pages, "missing pages", first["id"])
        require(all(parts[r] == targets.get(r, 1) for r in parts), "cut count", first["id"])
    for e, count in counts.items():
        require(covered[e, 0] == covered[e, 1] == count, "missing tokens", e)
