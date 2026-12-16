"""Pool two graph captures per revision and flag changes outside three percent."""

import json
import sys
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


root = Path(sys.argv[1])
before, after = (release(root, key) for key in ("m45", "m46"))
assert before.keys() == after.keys()
print("| Route | B | M4.5 µs | M4.6 µs | Change | Maximum round drift | Outside ±3% |")
print("|---|---:|---:|---:|---:|---:|---|")
for key, runs in before.items():
    new = after[key]
    x, y = (median(a + b) for a, b in (runs, new))
    drift = max(abs(median(b) / median(a) - 1) for a, b in (runs, new))
    ratio = y / x - 1
    print(
        f"| {key[0]} | {key[1]} | {x:.2f} | {y:.2f} | {ratio:+.2%} | {drift:.2%} | {'yes' if abs(ratio) > 0.03 else ''} |"
    )


def traces(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    assert all(not r["stamp"]["dirty"] for r in rows)
    return {(r["routing"], r["bucket"]): r["trace"] for r in rows}


a = traces(Path("reports/m4.5/results/profile.jsonl"))
b = traces(root / "profile.jsonl")
assert a.keys() == b.keys() == before.keys()
print(
    "\nDiagnostic changes from separate traces. Times are microseconds and wait changes are percentage points. Windows use differences of marker medians.\n"
)
print(
    "| Route | B | IDs | Plan | Plan to first expert | First expert to last W13 | Last W13 to last W2 | W2 to combine | Weight | Activation | Geometry changes |"
)
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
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
    cells = [f"{right - left:+.2f}" for left, right in zip(delta, delta[1:])]
    for name in ("weight_wait", "act_wait"):
        cells.append(f"{(new[name] - old[name]) * 100:+.1f}")
    geom = new["geometry"]
    changes = [
        f"{name} {value} → {geom[name]}"
        for name, value in old["geometry"].items()
        if value != geom[name]
    ]
    print("| " + " | ".join([key[0], str(key[1]), *cells, ", ".join(changes)]) + " |")
