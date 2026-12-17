"""Summarize the complete E1, E2 and E5 diagnostic grid."""

import json
import sys
from pathlib import Path
from statistics import median

points = {}
for file in Path(sys.argv[1]).glob("*.jsonl"):
    stamp, *rows = map(json.loads, file.read_text().splitlines())
    assert not stamp["stamp"]["dirty"]
    for r in rows:
        key = (r["key"], r["b"], r["dist"], r["case"])
        assert key not in points and "error" not in r, key
        points[key] = r
print("\n### Paired changes against cost\n")
print("| Shape | Mechanism | Cases | Median change | Minimum | Maximum | Faster cases |")
print("|---|---|---:|---:|---:|---:|---:|")
for name, n in (("W1", 21), ("W5", 5)):
    cases = {k[-1] for k in points if k[0] == name}
    assert len(cases) == n
    for case in sorted(cases - {"cost"}):
        changes = []
        for b in [1, 16, 64, 256, 1024]:
            for dist in ["natural", "uniform", "zipf:1.2", "hot:8"]:
                ref = points[name, b, dist, "cost"]["latency_us"]["median"]
                alt = points[name, b, dist, case]["latency_us"]["median"]
                changes.append(alt / ref - 1)
        print(
            f"| {name} | {case} | {len(changes)} | {median(changes):+.2%} | {min(changes):+.2%}"
            f" | {max(changes):+.2%} | {sum(x < 0 for x in changes)} |"
        )
print("\n### Error and trace cost across routes and buckets\n")
print(
    "| Shape | Mechanism | Median trace overhead | Median makespan APE |"
    " Worst B | Route | Predicted µs | Observed µs | Weight wait | Activation wait |"
)
print("|---|---|---:|---:|---:|---|---:|---:|---:|---:|")
for name, case in sorted({(k[0], k[-1]) for k, v in points.items() if "prediction" in v}):
    rows = [r for k, r in points.items() if k[0] == name and k[-1] == case]
    overhead = median(r["trace_overhead"] for r in rows)
    print(f"| {name} | {case} | {overhead:+.2%} |", end=" ")
    if not rows[0]["prediction"]["available"]:
        print("— | — | — | — | — | — | — |")
        continue
    worst = max(rows, key=lambda r: r["prediction_ape"])
    span = worst["prediction"]["makespan"]
    trace = worst["trace"]
    print(
        f"{median(r['prediction_ape'] for r in rows):.2f}% | {worst['b']} | {worst['dist']} |"
        f" {span['predicted_ns'] / 1000:.2f} | {span['actual_ns'] / 1000:.2f} |"
        f" {trace['weight_wait']:.2%} | {trace['act_wait']:.2%} |"
    )
