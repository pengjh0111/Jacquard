"""Relate measured gaps to separate schedule traces on the same input."""

import json
import sys
from pathlib import Path
from statistics import geometric_mean, median

root = Path(sys.argv[1])
methods = ("jq-default", "jq-manual", "jq-manual-natural")
print("# Comparison diagnostics\n")
print("Speedup is the geometric mean of fastest eligible baseline time divided by")
print("Jacquard time across matched cases. Counts give wins and total eligible points.\n")
print("| Shape | Schedule | Wins | Points | Speedup | Median SoL ratio |")
print("|---|---|---:|---:|---:|---:|")
gaps = []
summaries = []
for key in ("W1", "W2", "W3", "W4", "W5"):
    stamp, *traces = map(json.loads, (root / f"{key}_trace.jsonl").read_text().splitlines())
    assert not stamp["stamp"]["dirty"] and stamp["seed"] == 919
    profile = {(r["dist"], r["b"]): r for r in traces}
    assert len(profile) == len(traces) == 60
    summaries.append(
        (
            key,
            [
                median(r[k] for r in traces)
                for k in ("operand_wait", "fill", "imbalance", "plan_ns")
            ],
        )
    )
    meta, *manual = map(json.loads, (root / f"{key}_manual.jsonl").read_text().splitlines())
    assert not meta["stamp"]["dirty"] and meta["seed"] == stamp["seed"]
    transfers = {(t["dist"], t["b"], t["source"]): t for t in manual}
    assert len(transfers) == len(manual) == (77 if key == "W1" else 25)
    rows = []
    for mode in ("full", "experts"):
        data = json.loads((root / f"{key}_{mode}.json").read_text())
        assert not data["stamp"]["dirty"] and data["seed"] == stamp["seed"]
        rows.extend(data["rows"])
    for method in methods:
        ratios, sol = [], []
        for row in rows:
            r = row["attempts"][-1]["results"]
            jq = r.get(method, {})
            if "fastest_ratio" not in jq:
                continue
            ratio = jq["fastest_ratio"]
            ratios.append(ratio)
            sol.append(jq["sol_ratio"])
            if ratio < 1:
                eligible = {
                    m: v["median"]
                    for m, v in r.items()
                    if m not in methods and v.get("graph") and v["source"] != "untuned"
                }
                best = min(eligible, key=eligible.get)
                assert abs(eligible[best] / jq["median"] - ratio) < 1e-9
                pair = row["dist"], row["b"]
                source = "natural" if method.endswith("-natural") else row["dist"]
                measurement = (
                    profile[pair] if method == "jq-default" else transfers[(*pair, source)]
                )
                gaps.append(
                    (
                        key,
                        row["dist"],
                        row["b"],
                        method,
                        best,
                        jq["median"] - eligible[best],
                        measurement,
                    )
                )
        if ratios:
            print(
                f"| {key} | {method} | {sum(r > 1 for r in ratios)} | {len(ratios)} |"
                f" {geometric_mean(ratios):.3f} | {median(sol):.3f} |"
            )

print("\n## Default trace medians over all 60 cases per workload\n")
print("| Shape | Operand wait | Fill | Peak / mean busy | Plan µs |")
print("|---|---:|---:|---:|---:|")
for key, (wait, fill, imbalance, plan) in summaries:
    print(f"| {key} | {wait:.2%} | {fill:.2%} | {imbalance:.3f} | {plan / 1000:.2f} |")

print("\n## Slower cases\n")
print("Each gap uses the final ABBA attempt. Separate traces use the indicated schedule.")
print("Tail is the difference between latest and median active SM finish. Weight and activation")
print("medians can come from different workers. Event wait pools cycles across the compute role.\n")
print(
    "| Shape | Route | B | Schedule | Fastest | Gap µs | Plan µs | First expert µs |"
    " Weight | Activation | Event | Fill | Tail µs | Peak / mean busy |"
)
print("|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for key, dist, b, method, best, gap, t in gaps:
    cells = (
        f"{t['plan_ns'] / 1000:.2f} | {t['first_expert_ns'] / 1000:.2f}"
        f" | {t['weight_wait']:.1%} | {t['act_wait']:.1%} | {t['event_wait']:.1%}"
        f" | {t['fill']:.1%} | {t['tail_ns'] / 1000:.2f} | {t['imbalance']:.3f}"
    )
    print(f"| {key} | {dist} | {b} | {method} | {best} | {gap:.2f} | {cells} |")
