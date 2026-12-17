"""Find the largest observed change between sampled stages for each ABBA outlier."""

import json
import sys
from pathlib import Path
from statistics import median

folder = Path(sys.argv[1])
ab = Path(sys.argv[2])
revisions = (
    Path(__file__)
    .with_name("stages.sh")
    .read_text()
    .split("for rev in ")[1]
    .splitlines()[0]
    .split()
)
devices = set()


def release(path):
    data = json.loads(path.read_text())
    assert not data["stamp"]["dirty"]
    assert data["before"]["uuid"] == data["after"]["uuid"]
    devices.add(data["before"]["uuid"])
    result = {(r["routing"], r["bucket"]): r["samples_us"] for r in data["rows"]}
    assert len(result) == 44 and all(len(samples) == 50 for samples in result.values())
    return result


def pooled(name):
    a, b = [release(ab / f"{name}{suffix}.json") for suffix in "ab"]
    return {k: median(a[k] + b[k]) for k in a}


before, after = pooled("m45"), pooled("m46")
runs = [release(folder / f"{rev}.json") for rev in revisions]
assert len(devices) == 1
print("# Default latency by revision\n")
print("One 50-replay graph per cell, in µs. Each column uses a clean isolated build.\n")
print("| Route | B | " + " | ".join(revisions) + " |")
print("|---|---:|" + "---:|" * len(revisions))
leads = []
for dist, b in before:
    key = dist, b
    values = [median(run[key]) for run in runs]
    print(f"| {dist} | {b} | " + " | ".join(f"{v:.2f}" for v in values) + " |")
    change = after[key] / before[key] - 1
    if abs(change) > 0.03:
        diffs = [y - x for x, y in zip(values, values[1:], strict=False)]
        j = max(range(len(diffs)), key=lambda j: diffs[j] * change)
        leads.append(
            (dist, b, change, revisions[j], revisions[j + 1], diffs[j], values[-1] / values[0] - 1)
        )
print("\n## Largest same-direction step for each ABBA outlier\n")
print("The step includes any intervening commits. The scan runs in chronological order.")
print("It cannot separate compiler variation, drift and simultaneous code changes.\n")
print("| Route | B | ABBA | From | To | Step µs | Scan overall |")
print("|---|---:|---:|---|---|---:|---:|")
for dist, b, change, start, stop, step, span in leads:
    print(f"| {dist} | {b} | {change:+.2%} | {start} | {stop} | {step:+.2f} | {span:+.2%} |")

print("\n## Independent ABBA repeats\n")
print("Two captures per revision. Changes use the pooled medians.\n")
print("| Route | B | From | To | Before µs | After µs | Change | Maximum round drift |")
print("|---|---:|---|---|---:|---:|---:|---:|")
for old, new in [("43bca98", "2b45938"), ("e444b7d", "617ab5d")]:
    captures = [
        [release(Path(sys.argv[3]) / f"{rev}-{i}.json") for i in "ab"] for rev in (old, new)
    ]
    assert len(devices) == 1
    for key in before:
        x, y = [median(a[key] + b[key]) for a, b in captures]
        drift = max(abs(median(b[key]) / median(a[key]) - 1) for a, b in captures)
        print(
            f"| {key[0]} | {key[1]} | {old} | {new} | {x:.2f} | {y:.2f}"
            f" | {y / x - 1:+.2%} | {drift:.2%} |"
        )
