"""Replay native R52 decomposition records, with an independent channel oracle."""

import json
import lzma
import subprocess
import sys
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matrix import RELEASE, WORKLOADS


@cache
def compare(start: int, end: int, pages: int, channels: int, bands: int) -> tuple:
    if channels % pages or channels % bands or not 0 <= start < end <= pages:
        raise ValueError(f"incompatible page and band domain {start, end, pages, channels, bands}")
    page = channels // pages
    band = channels // bands
    expected = {x // band for x in range(start * page, end * page)}
    actual = set(range(start * bands // pages, (end * bands + pages - 1) // pages))
    return tuple(sorted(actual)), len(expected - actual), len(actual - expected)


def replay(row: dict) -> dict:
    _, inner, experts, _, shared = WORKLOADS[row["w"]]
    slots = defaultdict(dict)
    geometry = {}
    counts = Counter(
        dict(
            missing=0,
            extra=0,
            duplicate=0,
            shorter=0,
            down=0,
            lease_union=0,
            unit_notifications=0,
            contributions=0,
            shared=0,
        )
    )
    for item in row["leases"]:
        _, p, e, lo, hi, a, b, blocks, part, parts, width, _, _, _, _, bands, _, _, _, pages = item
        if e == experts:
            if not shared:
                raise ValueError("unexpected shared work")
            counts["shared"] += 1
            continue
        if p == 0:
            record = (blocks, bands, parts, width)
            if geometry.setdefault(e, record) != record:
                raise ValueError("producer geometry")
            for u in range(lo, hi):
                key = e, u % blocks, u // blocks
                if part in slots[key]:
                    counts["duplicate"] += 1
                slots[key][part] = (a, b, pages)
            continue
        n, target, splits, w = geometry[e]
        if (n, w) != (blocks, width):
            raise ValueError("block mismatch")
        selected, missing, extra = compare(a, b, pages, inner, target)
        counts["down"] += 1
        counts["shorter"] += len(selected) < target
        counts["unit_notifications"] += (hi - lo) * len(selected)
        counts["lease_union"] += min(hi - lo, blocks) * len(selected)
        counts["contributions"] += (hi - lo) * len(selected) * splits
        counts["missing"] += missing
        counts["extra"] += extra
    for e, (blocks, bands, parts, _) in geometry.items():
        for block in range(blocks):
            for band in range(bands):
                entries = slots[e, block, band]
                counts["missing"] += len(set(range(parts)) - entries.keys())
                counts["extra"] += len(entries.keys() - set(range(parts)))
                cursor = 0
                for index in sorted(entries):
                    a, b, pages = entries[index]
                    if cursor != a or b <= a or b > pages:
                        raise ValueError("contribution coverage")
                    cursor = b
                if entries and cursor != pages:
                    raise ValueError("missing tail")
    if any(counts[k] for k in ("missing", "extra", "duplicate")):
        raise ValueError(counts)
    return dict(key=[row["w"], row["route"], row["b"]], **counts, early_release=None)


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


with lzma.open("reports/m5.2/results/logical.jsonl.xz") as source:
    rows = [replay(json.loads(line)) for line in source]
if len(rows) != len(RELEASE) or {tuple(r["key"]) for r in rows} != set(RELEASE):
    raise ValueError("incomplete historical keys")
print(
    json.dumps(
        dict(
            command="bash reports/m5.3.1/experiments/coverage/run.sh",
            commit=git("rev-parse", "HEAD"),
            dirty=bool(git("status", "--porcelain")),
            rows=rows,
        )
    )
)
