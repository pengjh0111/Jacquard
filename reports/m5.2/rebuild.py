"""Rebuild the controlled sample table with the Python standard library."""

import csv
import gzip
import json
from pathlib import Path
from statistics import geometric_mean, median

root = Path(__file__).parent / "results"
expected = {
    (w, r, b)
    for w in ("W1", "W5")
    for r in ("natural", "uniform", "zipf:1.2", "hot:8")
    for b in (1, 4, 16, 64, 256, 1024)
}
expected |= {(w, r, b) for w in ("W2", "W4") for r in ("natural", "hot:8") for b in (1, 64, 1024)}
base = {}
uuid = None
rows = []
for name in ("reference", "opening", "tail", "selected"):
    path = root / (name + ".jsonl.gz")
    if not path.exists():
        continue
    seen = set()
    with gzip.open(path, "rt") as data:
        for s in data:
            item = json.loads(s)
            stamp = item["stamp"]
            uuid = uuid or stamp["uuid"]
            assert not stamp["dirty"] and uuid == stamp["uuid"]
            point = (item["w"], item["route"], item["b"])
            assert point not in seen
            seen.add(point)
            last = item["runs"][-1]
            us = median((last["A"][1], last["B"][1]))
            if name == "reference":
                base[point] = us
            a = item["overhead_us"]
            timing = item["timing_ns"]
            rows.append(
                dict(
                    revision=name,
                    commit=stamp["commit"],
                    gpu=uuid,
                    w=point[0],
                    route=point[1],
                    b=point[2],
                    layers=item["layers"],
                    us=us,
                    ratio=base[point] / us,
                    drift=last["drift"],
                    attempts=len(item["runs"]),
                    bootstrap_us=timing["bootstrap"] / 1000,
                    exit_lag_us=(timing["exit"] - timing["last_notify"]) / 1000,
                    **{
                        key + "_pct": (value / a["plain"] - 1) * 100
                        for key, value in a.items()
                        if key != "plain"
                    },
                    workspace=item["workspace"],
                    max_error=max(item["errors"]),
                )
            )
    assert seen == expected
    core = [x for x in rows if x["revision"] == name and x["w"] in ("W1", "W5")]
    print(
        name,
        len(seen),
        "points, core",
        len(core),
        "drift",
        sum(x["drift"] > 0.03 for x in core),
        "ratio",
        round(geometric_mean(x["ratio"] for x in core), 4),
    )
    for key in (
        "bootstrap_us",
        "exit_lag_us",
        "timestamps_pct",
        "plan_pct",
        "trace_pct",
        "timing_pct",
    ):
        print(key, round(median(x[key] for x in core), 3))
    print(
        "W1 natural",
        [(x["b"], round(x["us"], 3)) for x in core if x["w"] == "W1" and x["route"] == "natural"],
    )
with (root / "core.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
