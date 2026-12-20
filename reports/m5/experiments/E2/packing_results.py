"""Summarize the paired same-geometry packing run without mixing it into acceptance."""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

out = Path(sys.argv[1]) / "E2"
by_case = defaultdict(list)
for row in map(json.loads, (out / "packing.jsonl").read_text().splitlines()):
    assert not row["stamp"]["dirty"]
    for a, b in zip(row["default"], row["table"], strict=True):
        assert a == b or (a["kind"] == "permute" and b == dict(a, kind="stream"))
    by_case[row["route"], row["b"]].append(row)
assert len(by_case) == 4
text = [
    "# Controlled packing comparison",
    "",
    "Only the permute entries are changed to streaming. Width, S, mode, prices, controller count and lease targets stay unchanged. Each pair uses the same graph protocol. Samples from the two forward and reverse rounds are pooled.",
    "",
    "| Route | B | Default µs | Without packing µs | Ratio | Median packed experts |",
    "|---|---:|---:|---:|---:|---:|",
]
for (route, b), rows in by_case.items():
    assert [r["case"] for r in rows] == ["table", "stream", "stream", "table"]

    def time(name):
        return median(t for r in rows if r["case"] == name for t in r["samples"])

    base = time("table")
    plain = time("stream")
    packed = median(r["packed"] for r in rows if r["case"] == "table")
    text.append(
        f"| {route} | {b} | {base:.2f} | {plain:.2f} | {base / plain:.3f} | {packed} |"
    )
(out / "packing.md").write_text("\n".join(text) + "\n")
