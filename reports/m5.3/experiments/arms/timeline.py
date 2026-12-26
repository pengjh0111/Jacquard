"""Correlate frame keys in a single timing launch, keeping plan and trace separate."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np


def distribution(v):
    return [len(v), *np.percentile(v, [10, 50, 90]).tolist()] if len(v) else [0]


def reduce(file):
    info = json.loads(file.read_text())
    with gzip.open(file.with_suffix(".gz")) as f:
        experts = json.load(f)["layer"]["experts"]
    data = np.load(file.with_suffix(".npz"))
    a = data["a"]
    origin = int(data["t"][:, 0].min())
    a[:, 1] -= origin

    def event(i):
        return a[a[:, 2] == i]

    full, first, last, lease, desc, epi = map(event, [74, 75, 76, 77, 78, 73])
    for v in [full, last, lease, desc, epi]:
        assert np.array_equal(v[:, 0], first[:, 0])
    assert np.array_equal(first[:, 3], epi[:, 3])
    assert (
        np.all(full[:, 1] <= first[:, 1])
        and np.all(first[:, 1] <= last[:, 1])
        and np.all(last[:, 1] <= epi[:, 1])
    )
    group = first[:, 0]
    shared = ((desc[:, 3] >> 16) & 0x3FFF) == experts
    phase = desc[:, 3] >> 31
    same = group[:-1] == group[1:]
    gap = first[1:, 1] - last[:-1, 1]
    tail = epi[:-1, 1] - last[:-1, 1]
    to_full = full[1:, 1] - epi[:-1, 1]
    same_lease = lease[:-1, 3] == lease[1:, 3]
    change = phase[:-1] != phase[1:]
    assert np.all(to_full[same] >= 0)
    gaps = {
        k: dict(
            gap=distribution(gap[m]),
            epilogue=distribution(tail[m]),
            to_full=distribution(to_full[m]),
        )
        for k, m in {
            "same": same & same_lease,
            "different": same & ~same_lease & ~change,
            "phase": same & change,
        }.items()
    }
    concurrent = 0
    for cta in np.unique(group // info["warps"]):
        idx = np.where(group // info["warps"] == cta)[0]
        order = idx[np.argsort(first[idx, 1])]
        concurrent += int(np.sum(first[order[1:], 1] < np.maximum.accumulate(last[order[:-1], 1])))
    trace = np.load(file.with_suffix(".npy"))
    roles = {
        str(k): dict(
            tasks=int(np.sum(trace["kind"] == k)),
            warp_cycles=int(
                np.sum(
                    trace["cycles"][trace["kind"] == k].astype(float)
                    * trace["executors"][trace["kind"] == k]
                )
            ),
        )
        for k in (4, 5, 6, 7)
    }
    winners = event(82)
    winners = winners[winners[:, 3] > 0]
    return dict(
        stamp=info["stamp"],
        w=info["w"],
        r=info["route"],
        b=info["b"],
        layout=info["n"],
        perturbation=info["overhead_us"],
        timing_ns=dict(
            routed_mma=int(first[~shared, 1].min()),
            shared_mma=int(first[shared, 1].min()) if shared.any() else None,
            last_mma=int(last[:, 1].max()),
            last_epilogue=int(epi[:, 1].max()),
            last_sum=int(winners[:, 1].max()),
            last_notify=int(event(47)[:, 1].max()),
            exit=int(event(19)[:, 1].max()),
            boundaries=gaps,
        ),
        chains=len(group),
        overlaps=concurrent,
        roles=roles,
        delegated=int(trace["delegated"][trace["kind"] == 5].sum()),
        per_warp_peak=int(np.bincount(a[:, 0]).max()),
        sample=[
            [int(v) for v in a]
            for a in zip(
                group[:4],
                first[:4, 3],
                lease[:4, 3],
                full[:4, 1],
                first[:4, 1],
                last[:4, 1],
                epi[:4, 1],
                strict=True,
            )
        ],
    )


if __name__ == "__main__":
    files = sorted((Path(sys.argv[1]) / "data").glob("*.json"))
    with gzip.open(sys.argv[2], "wt") as f:
        for file in files:
            print(json.dumps(reduce(file)), file=f)
    print(len(files))
