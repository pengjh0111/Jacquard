"""Reduce one revision's scratch arrays. Keep clocks local to each invocation."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np


def intervals(p):
    with gzip.open(p.with_suffix(".gz")) as f:
        plan = json.load(f)
    assert all(
        lease["issues"] == 1 and lease["end_ns"] >= lease["issue_ns"] for lease in plan["leases"]
    )
    row = json.loads(p.read_text())
    data = np.load(p.with_suffix(".npz"))
    a, t = data["a"], data["t"]
    t0 = int(t[:, 0].min())
    a[:, 1] -= t0
    warps = row["warps"]

    def events(k):
        return a[a[:, 2] == k]

    def stamps(k):
        return events(k)[:, 1]

    launch = events(83)
    page = events(62)
    assert np.array_equal(page[:, 0], launch[:, 0])
    shared = launch[:, 3] == plan["layer"]["experts"]
    first, last, lease, desc = map(events, (75, 76, 77, 78))
    assert all(np.array_equal(first[:, 0], v[:, 0]) for v in (last, lease, desc))
    sm = first[:, 0] // warps
    order = np.lexsort((first[:, 1], sm))
    left, right = order[:-1], order[1:]
    valid = sm[left] == sm[right]
    left, right = left[valid], right[valid]
    gap = np.maximum(0, first[right, 1] - last[left, 1])
    phase = desc[:, 3] >> 31
    same = lease[left, 3] == lease[right, 3]
    moved = (desc[right, 3] >> 30) & 1
    initial = np.r_[True, np.diff(sm[left]) != 0]
    row["boundary_ns"] = {}
    for label, mask in {
        "same": same,
        "new": ~same,
        "phase": phase[left] != phase[right],
        "moved": moved.astype(bool),
        "initial": initial,
        "later": ~initial,
    }.items():
        z = gap[mask]
        row["boundary_ns"][label] = dict(
            n=len(z),
            hidden=int((z == 0).sum()),
            sum=int(z.sum()),
            p50=float(np.median(z)) if len(z) else None,
        )
    row["timing_ns"] = dict(
        counts=int(t[:, 3].min()) - t0,
        bootstrap=int(np.median(t[:, 4] - t[:, 3])),
        routed_page=int(page[~shared, 1].min()),
        shared_page=int(page[shared, 1].min()) if shared.any() else None,
        first_mma=int(first[:, 1].min()),
        last_mma=int(last[:, 1].max()),
        last_finish=int(stamps(79).max()),
        last_notify=int(stamps(47).max()),
        exit=int(stamps(19).max()),
        max_depart=int((stamps(19) - stamps(18)).max()),
    )
    row["calls"] = {
        str(k): len(stamps(k))
        for k in (40, 41, 42, 43, 44, 47, 53, 54, 55, 56, 60, 65, 68, 72, 75, 80)
    }
    row["calls"]["sums"] = int(events(82)[:, 3].sum())
    row["logical_partial_bytes"] = sum(
        4 * 64 * max(1, lease["token_rows"] // 64, lease["states"]) * lease["count"]
        for lease in plan["leases"]
        if lease["first_parts"] > 1
    )
    mode = "internal" if row["route"] == "natural" else "external"
    path = p.parents[1] / "art" / row["w"] / mode / "L0" / "prod"
    manifest = json.loads((path / "manifest.json").read_text())
    row["workspace"] = manifest["workspace"]["bytes"]
    row["schedule"] = json.loads((path / "schedule.json").read_text())
    return row


if __name__ == "__main__":
    with gzip.open(sys.argv[2], "wt") as f:
        for p in sorted((Path(sys.argv[1]) / "data").glob("*.json")):
            print(json.dumps(intervals(p), separators=(",", ":")), file=f)
