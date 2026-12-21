"""Run the D6 simulator on new service intervals from the same timing launch."""

import gzip
import json
import lzma
import os
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from model import replay

root = Path(os.environ["JQ_DIAG"])


def capture(row):
    w, b, r = row["w"], row["b"], row["route"]
    name = f"{w}-{r}-{b}"
    with gzip.open(root / "data" / (name + ".gz")) as f:
        plan = json.load(f)
    events = np.load(root / "data" / (name + ".npz"))["a"]
    first, last, ids, desc = (events[events[:, 2] == k] for k in (75, 76, 77, 78))
    assert all(np.array_equal(first[:, 0], x[:, 0]) for x in (last, ids, desc))
    t0 = int(first[:, 1].min())
    groups = defaultdict(list)
    cap = row["schedule"]["compile"]["fragments"]["capacity"]
    for a, z, i, d in zip(first, last, ids, desc, strict=True):
        groups[int(a[0]) // row["warps"]].append(
            (int(a[3]), int(i[3]), (int(d[3]) >> 31) & 1, int(a[1]) - t0, int(z[1]) - t0)
        )
    launch = {}
    delays = defaultdict(list)
    planes = defaultdict(dict)
    for sm, q in groups.items():
        q.sort()
        launch[sm] = min(x[3] for x in q)
        for j, (_, lid, phase, start, end) in enumerate(q):
            planes[phase, sm].setdefault(lid, []).append(end - start)
            if j >= cap:
                delays[phase, int(q[j - cap][1] != lid)].append(max(0, start - q[j - cap][4]))
    # Only invariant cuts and logical IDs cross launches. Ownership,
    # start and finish times all come from the timing launch.
    leases = plan["leases"]
    assert {p for p, _ in planes} == {0, 1}
    assert sorted(i for seq in planes.values() for i in seq) == list(range(len(leases)))
    producers = defaultdict(list)
    needs = []
    for lease in leases:
        i, e = lease["id"], lease["expert"]
        unit = range(lease["begin"], lease["end"])
        blocks = lease["blocks"]
        assert sum(len(v.get(i, [])) for v in planes.values()) == len(unit)
        if not lease["projection"]:
            width = (lease["token_rows"] or 64 * lease["states"]) // 2
            for u in unit:
                x = (u // blocks) * width
                producers[e, u % blocks].append((i, x, x + width))
        else:
            pending = set()
            span = set()
            lo, hi = lease["page"] * plan["page_k"][1], lease["stop"] * plan["page_k"][1]
            for block in {u % blocks for u in unit}:
                for j, a, z in producers[e, block]:
                    pending.add(j)
                    if a < hi and z > lo:
                        span.add(j)
            assert span
            needs.append([i, sorted(pending), sorted(span)])
    return [
        w,
        b,
        r,
        row.get("n", "L0"),
        plan["workers"],
        cap,
        int(last[:, 1].max()) - t0,
        round(1000 * row["overhead_us"]["plain"]),
        list(launch.items()),
        [[p, c, median(ds)] for (p, c), ds in delays.items()],
        [[p, sm, list(items.items())] for (p, sm), items in planes.items()],
        needs,
    ]


with gzip.open(root / "core.jsonl.gz", "rt") as f, lzma.open(root / "replay.jsonl.xz", "wt") as g:
    for row in map(json.loads, f):
        inputs = capture(row)
        print(row["w"], row["b"], row["route"], replay(inputs)["error"], flush=True)
        print(json.dumps(dict(stamp=row["stamp"], inputs=inputs), separators=(",", ":")), file=g)
