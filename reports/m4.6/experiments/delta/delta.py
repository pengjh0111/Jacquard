"""Pool two graph captures per revision and flag changes outside three percent."""

import argparse
import json
from pathlib import Path
from statistics import median


def release(root, key):
    result = {}
    for run in ("a", "b"):
        data = json.loads((root / f"{key}{run}.json").read_text())
        assert not data["stamp"]["dirty"]
        for item in data["rows"]:
            result.setdefault((item["routing"], item["bucket"]), []).append(item["samples_us"])
    return result


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("--before-profile", type=Path)
args = parser.parse_args()
root = args.root
outliers = {}
before, after = (release(root, key) for key in ("m45", "m46"))
assert before.keys() == after.keys()
print("| Route | B | M4.5 µs | M4.6 µs | Change | Maximum round drift | Outside ±3% |")
print("|---|---:|---:|---:|---:|---:|---|")
for key, runs in before.items():
    new = after[key]
    x, y = (median(a + b) for a, b in (runs, new))
    drift = max(abs(median(b) / median(a) - 1) for a, b in (runs, new))
    ratio = y / x - 1
    if abs(ratio) > 0.03:
        outliers[key] = ratio
    print(
        f"| {key[0]} | {key[1]} | {x:.2f} | {y:.2f} | {ratio:+.2%} | {drift:.2%} |"
        f" {'yes' if abs(ratio) > 0.03 else ''} |"
    )


def traces(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    assert all(not r["stamp"]["dirty"] for r in rows)
    return {(r["routing"], r["bucket"]): r["trace"] for r in rows}


a = traces(args.before_profile or root / "profile45.jsonl")
b = traces(root / "profile.jsonl")
assert a.keys() == b.keys() == before.keys()
print(
    "\nDiagnostic changes from separate traces. Times are microseconds and wait changes are"
    " percentage points. Windows use differences of marker medians.\n"
)
print(
    "| Route | B | IDs | Plan | Plan to first expert | First expert to W13 |"
    " W13 to W2 | W2 to combine | Weight | Activation | Geometry changes |"
)
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
windows = ["IDs", "planning", "plan to expert", "expert to W13", "W13 to W2", "W2 to combine"]
largest = {}
for key, old in a.items():
    new = b[key]
    times = [
        "ids_visible_ns",
        "plan_done_ns",
        "first_expert_ns",
        "last_w13_ns",
        "last_w2_ns",
        "combine_done_ns",
    ]
    delta = [0] + [(new[t] - old[t]) / 1000 for t in times]
    spans = [right - left for left, right in zip(delta, delta[1:], strict=False)]
    cells = [f"{v:+.2f}" for v in spans]
    if key in outliers:
        i = max(range(len(spans)), key=lambda j: spans[j] * outliers[key])
        largest[key] = (windows[i], spans[i]) if spans[i] * outliers[key] > 0 else ("none", 0)
    for name in ("weight_wait", "act_wait"):
        cells.append(f"{(new[name] - old[name]) * 100:+.1f}")
    geom = new["geometry"]
    changes = [
        f"{name} {value} → {geom[name]}"
        for name, value in old["geometry"].items()
        if value != geom[name]
    ]
    print("| " + " | ".join([key[0], str(key[1]), *cells, ", ".join(changes)]) + " |")

print(f"\n{len(outliers)} of {len(before)} differences exceed ±3%.")
print("The largest window change in the same direction is a diagnostic lead.")
print(
    "Separate traced calls have additional overhead. The deltas do not apportion untraced time.\n"
)
print("| Route | B | Change | Window | Δ µs |")
print("|---|---:|---:|---|---:|")
for key, ratio in outliers.items():
    window, value = largest[key]
    print(f"| {key[0]} | {key[1]} | {ratio:+.2%} | {window} | {value:+.2f} |")
