"""Reduce disjoint controller, warp and plan observations from a completed capture."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np


def summary(values):
    if not len(values):
        return None
    return dict(
        n=len(values),
        total=int(sum(values)),
        p50=float(np.median(values)),
        p90=float(np.percentile(values, 90)),
        max=int(max(values)),
    )


def detail(file):
    info = json.loads(file.read_text())
    with gzip.open(file.with_suffix(".gz")) as f:
        plan = json.load(f)
    a = np.load(file.with_suffix(".npz"))["a"]
    order = np.argsort(a[:, 2], kind="stable")
    ids, starts, counts = np.unique(a[order, 2], return_index=True, return_counts=True)
    groups = {int(k): a[order[i : i + n]] for k, i, n in zip(ids, starts, counts, strict=True)}

    def events(k):
        return groups.get(k, a[:0])

    def duration(first, last, stop=False):
        x, y = events(first), events(last)
        if stop:
            x = x[:-1]
        assert np.array_equal(x[:, 0], y[:, 0]), (first, last, len(x), len(y))
        d = y[:, 1] - x[:, 1]
        assert (d >= 0).all()
        return d

    durations = {}
    for name, first, last in (
        ("build", 1, 13),
        ("pack", 15, 16),
        ("sample", 30, 31),
        ("reduce", 32, 33),
        ("receipt", 34, 35),
        ("sleep", 36, 37),
        ("decision", 31, 36),
        ("table", 44, 45),
        ("progress", 45, 46),
        ("notify", 46, 47),
        ("inbox", 48, 49),
        ("select", 50, 51),
        ("control", 65, 66),
        ("retire", 65, 67),
        ("merge", 68, 69),
        ("combine", 80, 82),
        ("issue", 43, 59),
        ("depart", 18, 19),
    ):
        durations[name] = summary(duration(first, last, name == "decision"))
    durations["round"] = summary(np.diff(events(30)[:, 1]))
    durations["winning_combine"] = summary(duration(80, 82)[events(82)[:, 3] > 0])
    durations["other_combine"] = summary(duration(80, 82)[events(82)[:, 3] == 0])
    launches = events(75)
    notify = int(events(47)[:, 1].max())
    final = int(events(19)[:, 1].max())
    stop = int(events(38)[0, 1])
    observed = events(82)
    sums = observed[observed[:, 3] > 0]
    end = events(76)[:, 1]
    phase = (events(78)[:, 3] >> 31) & 1
    start = int(events(1)[:, 1].min())
    assert len(launches) == len(events(79)) == len(events(53))
    assert len(events(44)) == len(events(43)) == len(events(47))
    assert len(events(41)) == len(events(42)) + len(events(43))
    assert len(events(54)) == len(events(55)) + len(events(56))
    timed = dict(
        count={str(k): int(n) for k, n in zip(ids, counts, strict=True)},
        ns=durations,
        controller_exit=stop - notify,
        exit=final - notify,
        last_sum_to_notify=notify - int(sums[:, 1].max()),
        last_eight_sums=sorted(map(int, notify - sums[:, 1]))[:8],
        phase_end=[int(end[phase == i].max()) - start for i in range(2)],
        arrivals=int(events(81)[:, 3].sum()),
        winners=int(sums[:, 3].sum()),
    )
    leases = plan["leases"]
    worker = np.zeros(plan["workers"], np.int64)
    old = live = 0
    for lease in leases:
        i = lease["executor"]
        worker[i] = max(worker[i], lease["end_ns"])
        if lease["first_parts"] > 1:
            assert lease["end"] == lease["begin"] + 1
            span = lease["token_rows"] or 64 * lease["states"]
            old += 4 * span * lease["width"]
            live += 4 * span * lease["count"]
    active = worker[worker != 0]
    transfers = plan["migrations"]
    moved = {lease["id"]: lease for lease in leases}
    deltas = [
        moved[x["id"]]["issue_ns"] - x["transfer_ns"]
        for x in transfers
        if x["destination"] == moved[x["id"]]["executor"]
    ]
    assert all(i >= 0 for i in deltas)
    trace = np.load(file.with_suffix(".npy"))
    c = trace[trace["kind"] == 5]
    per_warp = {
        k: summary(c[k].astype("i8"))
        for k in ("first_wait", "page_wait", "dispatch_cycles", "cycles")
    }
    return dict(
        stamp=info["stamp"],
        w=info["w"],
        route=info["route"],
        b=info["b"],
        timed=timed,
        trace=per_warp,
        plan=dict(
            full_split_bytes=old,
            active_split_bytes=live,
            last_worker=int(worker.argmax()),
            active=len(active),
            tail_ns=float(worker.max() - np.median(active)),
            transfer_issue_ns=summary(deltas),
            transfers=len(transfers),
            changed_owner=sum(lease["owner"] != lease["executor"] for lease in leases),
        ),
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with gzip.open(root / "detail.jsonl.gz", "wt") as f:
        for p in sorted((root / "data").glob("*.json")):
            print(json.dumps(detail(p)), file=f)
