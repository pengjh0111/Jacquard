"""Read the device lease log and verify coverage without computing a schedule."""

from collections import Counter, defaultdict
from typing import Any

import numpy as np

FIELDS = (
    "id owner executor projection expert block begin end rows pages count offset "
    "cost width issue_ns end_ns start_ns first_parts last_parts publish_ns issues states "
    "strategy switch_ns mode"
).split()


def decode(snapshot: np.ndarray, manifest: dict) -> dict[str, Any]:
    words = snapshot.view("<u8")
    if manifest["lease_words"] != len(FIELDS) or len(words) != 1 + int(words[0]) * len(FIELDS):
        raise ValueError("lease log disagrees with compiled layout")
    rows = words[1:].reshape(-1, len(FIELDS))
    return {
        "leases": [dict(zip(FIELDS, row, strict=True)) for row in rows.tolist()],
        "layer": manifest["layer"],
        "page_k": manifest["page_k"],
        "workers": manifest["kernels"][0]["grid"],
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
    for i, lease in enumerate(plan["leases"]):
        e, p, b = lease["expert"], lease["projection"], lease["block"]
        key = (e != shared, p, e, b, lease["begin"])
        require(lease["id"] == i and lease["issues"] == 1, "missing or duplicate execution", i)
        require(e in counts and p in (0, 1), "unknown work", key)
        require(previous is None or key > previous, "key order", key)
        previous = key
        worker = lease["executor"]
        require(0 <= worker < plan["workers"] and lease["owner"] == worker, "ownership", key)
        require(0 < lease["issue_ns"] <= lease["start_ns"] <= lease["end_ns"], "lifetime", key)
        require(issued[worker] <= lease["issue_ns"], "P1 issue order", key)
        issued[worker] = lease["issue_ns"]
        if p:
            require(0 < published[e, b] <= lease["start_ns"], "hidden dependency", key)
        else:
            published[e, b] = max(published[e, b], lease["publish_ns"])
        groups[e, p, b].append(lease)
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
