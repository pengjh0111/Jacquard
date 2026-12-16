"""Tabulate paired contrasts, measured trace overhead and forecasts."""

import json
import sys
from collections import defaultdict
from pathlib import Path

cases = defaultdict(dict)
for file in Path(sys.argv[1]).glob("*.jsonl"):
    stamp, *rows = map(json.loads, file.read_text().splitlines())
    assert not stamp["stamp"]["dirty"]
    for row in rows:
        cases[row["key"], row["b"], row["dist"]][row["case"]] = row

for name in sorted({k[0] for k in cases}):
    labels = list(next(v for k, v in cases.items() if k[0] == name))
    print(f"\n### {name} medians in microseconds\n")
    print("| B | Route | " + " | ".join(labels) + " |")
    print("|---|---|" + "---:|" * len(labels))
    for (key, b, dist), items in sorted(cases.items()):
        if key != name:
            continue
        cells = [
            f"{items[k]['latency_us']['median']:.2f}"
            if k in items and "error" not in items[k]
            else "—"
            for k in labels
        ]
        print(f"| {b} | {dist} | " + " | ".join(cells) + " |")

print(
    "\n| Shape | B | Route | Case | Plan µs | Wait | Fill | Trace overhead"
    " | Command median / p90 APE | Worker median / p90 APE | Worst worker | Makespan APE |"
)
print("|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for (key, b, dist), items in sorted(cases.items()):
    for name, row in items.items():
        if "prediction" not in row:
            continue
        trace = row["trace"]
        pred = row["prediction"]
        cells = []
        if pred["available"]:
            for unit in ("commands", "workers"):
                stats = pred["summary"][unit]
                cells.append(f"{stats['median_ape']:.1f}% / {stats['p90_ape']:.1f}%")
            cells.extend([str(stats["worst_worker"]), f"{pred['makespan']['ape']:.1f}%"])
        else:
            cells = ["—"] * 4
        print(
            f"| {key} | {b} | {dist} | {name} | {trace['planning_ns'] / 1000:.2f}"
            f" | {trace['operand_wait']:.1%} | {trace['fill']:.1%}"
            f" | {row['trace_overhead']:+.1%} | " + " | ".join(cells) + " |"
        )
