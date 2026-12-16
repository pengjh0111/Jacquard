"""Summarize acceptance events, spills and route transfers from search JSONL."""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def flat(obj, prefix=""):
    result = {}
    for key, value in obj.items():
        name = prefix + key
        if isinstance(value, dict):
            result.update(flat(value, name + "."))
        else:
            result[name] = value
    return result


root, winners = map(Path, sys.argv[1:3])
gains = defaultdict(list)
print(
    "| Workload | Point | Rounds | Seconds | Template µs | Winner µs | Gain | Legal"
    " | Invalid | With spills |"
)
print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for file in sorted(root.glob("W*/b*.jsonl")):
    rows = list(map(json.loads, file.read_text().splitlines()))
    if "rounds" not in rows[-1]:
        continue
    assert not rows[0]["stamp"]["dirty"]
    key = file.parent.name
    final = rows[-1]
    cfg = flat(rows[1]["resolved"])
    a = b = rows[1]["latency_us"]["median"]
    accepted = {}
    for r in rows:
        if "accepted" in r:
            gains[r["accepted"]].append(r["gain"])
            accepted = r["diff"]
            b = r["median"]
    assert (
        flat(json.loads((winners / key / file.with_suffix(".json").name).read_text()))
        == cfg | accepted
    )
    valid = [r for r in rows if r.get("legal")]
    spills = sum(any(r["spills"]) for r in valid)
    invalid = sum(r.get("legal") is False for r in rows)
    print(
        f"| {key} | {file.stem} | {final['rounds']} | {final['elapsed_s']:.1f} | {a:.2f}"
        f" | {b:.2f} | {1 - b / a:.2%} | {len(valid)} | {invalid} | {spills} |"
    )
print("\n| Accepted field | Count | Median gain | Maximum gain |")
print("|---|---:|---:|---:|")
for name, values in sorted(gains.items(), key=lambda x: -median(x[1])):
    print(f"| {name} | {len(values)} | {median(values):.2%} | {max(values):.2%} |")
print(
    "\n| Workload | B | Evaluated on | Trained on | Median µs"
    " | Relative to target winner | Relative to default |"
)
print("|---|---:|---|---|---:|---:|---:|")
for file in sorted(root.glob("W*/b*_transfer.json")):
    result = json.loads(file.read_text())
    assert not result["stamp"]["dirty"]
    for r in result["rows"]:
        if "relative_best" in r:
            values = " | ".join(
                f"{r[k]:.3f}" for k in ("median_us", "relative_best", "relative_default")
            )
        else:
            values = "unavailable | — | —"
        print(f"| {file.parent.name} | {r['b']} | {r['dist']} | {r['source']} | {values} |")
