"""Compare like-for-like values of the old and newly sampled device tables."""

import json
import sys
from pathlib import Path
from statistics import median


def values(row):
    for k, v in row.items():
        if isinstance(v, dict):
            yield from v["values"]
        elif k not in ("top_k", "experts"):
            yield v


old, new = [json.loads(Path(arg).read_text()) for arg in sys.argv[1:3]]
assert old["device"]["key"] == new["device"]["key"]
assert old["groups"].keys() == new["groups"].keys()
print(
    "| Group | Seconds | Matched nonzero values | Median change | Median absolute change"
    " | Zero to nonzero |"
)
print("|---|---:|---:|---:|---:|---:|")
for name, row in new["groups"].items():
    prior = old["groups"][name]
    data = json.loads((Path(sys.argv[3]) / f"calibration_{name}.json").read_text())
    assert data["group"] == row and not data["stamp"]["dirty"]
    assert prior.keys() == row.keys()
    diffs = []
    zeros = 0
    for key in row:
        if isinstance(row[key], dict):
            assert prior[key]["axes"] == row[key]["axes"]
        for x, y in zip(values({key: prior[key]}), values({key: row[key]}), strict=True):
            if x:
                diffs.append(y / x - 1)
            elif y:
                zeros += 1
    print(
        f"| {name} | {data['seconds']:.2f} | {len(diffs)} | {median(diffs):+.2%}"
        f" | {median(map(abs, diffs)):.2%} | {zeros} |"
    )
