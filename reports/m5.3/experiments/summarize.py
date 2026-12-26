"""Reduce archived, uninstrumented comparisons independently of CUDA."""

import gzip
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import geometric_mean, median

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results"


def read(name):
    with gzip.open(root / (name + ".jsonl.gz"), "rt") as f:
        rows = list(map(json.loads, f))
    assert all(not row["stamp"]["dirty"] for row in rows), name
    return rows


def describe(name, rows, get):
    for band, subset in [
        ("all", rows),
        ("small", [x for x in rows if x["b"] <= 4]),
        ("middle", [x for x in rows if 16 <= x["b"] <= 256]),
        ("large", [x for x in rows if x["b"] > 256]),
    ]:
        if not subset:
            continue
        vals = [get(x) for x in subset]
        stable = [
            v
            for x, v in zip(subset, vals, strict=True)
            if x.get("abba", [dict(drift=0)])[-1]["drift"] <= 0.03
        ]
        print(
            name,
            band,
            len(subset),
            round(geometric_mean(vals), 5),
            len(stable),
            round(geometric_mean(stable), 5) if stable else None,
            round(min(vals), 4),
            round(max(vals), 4),
        )


def clip(entries):
    return {(x["w"], x["r"], x["b"]): x for x in entries}


base, peer, arms = map(lambda x: clip(read(x)), ["baseline", "peer", "arms"])
assert len(base) == len(peer) == 71 and set(base) == set(peer) == {
    k for k in arms if k[1] != "frozen"
}
print(
    "tuned sources",
    Counter(x["attempts"][-1]["results"]["sglang-triton"].get("source") for x in peer.values()),
)
for name in ["f0_f1", "f1_f2"]:
    for boundary in ["normal", "frozen"]:
        rows = [
            dict(x, abba=x[name])
            for x in arms.values()
            if (x["r"] == "frozen") == (boundary == "frozen")
        ]
        describe(
            boundary + " " + name, rows, lambda x: x["abba"][-1]["B"][1] / x["abba"][-1]["A"][1]
        )
describe(
    "R/F1",
    [
        dict(v, delta=v["rotate"][-1]["A"][1] / arms[k]["f1_f2"][-1]["A"][1])
        for k, v in base.items()
    ],
    lambda x: x["delta"],
)
for layout in ["R", "F1", "F2"]:
    z = read(layout + "-gaps")
    assert len(z) == 60
    print(
        layout,
        "instrumented/plain",
        {
            name: median(x["perturbation"][name] / x["perturbation"]["plain"] for x in z)
            for name in z[0]["perturbation"]
        },
    )
    print(layout, "peak records", max(x["per_warp_peak"] for x in z))
    for b in [1, 64, 1024]:
        x = next(x for x in z if x["w"] == "W1" and x["r"] == "natural" and x["b"] == b)
        print(layout, b, x["timing_ns"], "overlap", x["overlaps"], x["chains"])
for source in ["variants", "slice", "shape", "early", "storage", "grid"]:
    if not (root / (source + ".jsonl.gz")).exists():
        continue
    data = read(source)
    for key in sorted({(x["label"], x["arm"]) for x in data}):
        describe(
            " ".join(key),
            [x for x in data if (x["label"], x["arm"]) == key],
            lambda x: x["abba"][-1]["A"][1] / x["abba"][-1]["B"][1],
        )
z = read("cooperation")
for i in range(3):
    pair = z[0]["pairs"][i]
    describe(
        pair["left"] + "/" + pair["right"],
        [dict(x, abba=x["pairs"][i]["runs"]) for x in z],
        lambda x: x["abba"][-1]["A"][1] / x["abba"][-1]["B"][1],
    )
for variant in ["self", "delegate", "stream", "restricted"]:
    print(
        variant,
        [
            (k, sum(x["roles"][variant][k] for x in z))
            for k in ["feeds", "chains", "distinct_lease_overlap"]
        ],
    )
if (root / "panels.jsonl.gz").exists():
    for name in ["weight", "activation"]:
        z = [dict(x, abba=x["trials"]) for x in read("panels") if x["share"] == name]
        describe(name, z, lambda x: x["abba"][-1]["A"][1] / x["abba"][-1]["B"][1])
for arm in ["F1", "F2"]:
    describe(
        "dot " + arm,
        [x for x in read("dot") if x["arm"] == arm],
        lambda x: x["abba"][-1]["A"][1] / x["abba"][-1]["B"][1],
    )
    z = [x for x in read("pressure") if x["arm"] == arm]
    total = [sum(v) for v in zip(*(r["counts"] for r in z), strict=True)]
    assert total[53] and sum(total[100:105]) == sum(total[114:118])
    print(
        arm,
        "queue attempts",
        sum(total[100:105]),
        "outcomes",
        total[100:105],
        "units",
        total[53],
        "window",
        total[40] + total[109],
        total[108],
        "full",
        total[105],
        "tickets",
        total[106],
        "lost",
        total[42],
        "dependency",
        total[56],
        "count",
        total[54],
        "perturbation",
        median(x["probe"] / x["base"] for x in z),
        "max_records",
        max(x["max_records"] for x in z),
    )
describe(
    "R/fixed",
    [dict(x, abba=x["rotate"]) for x in base.values()],
    lambda x: x["abba"][-1]["A"][1] / x["abba"][-1]["B"][1],
)

ratios = [
    v["f1_f2"][-1]["B"][1] / v["f1_f2"][-1]["A"][1]
    for k, v in arms.items()
    if k in base and all(x["resources"] == v["kernels"][0]["resources"] for x in v["kernels"][:3])
]
print("equal resources", len(ratios), geometric_mean(ratios))
valid = [
    v["f0_f1"][-1]["A"][1] / peer[k]["attempts"][-1]["results"]["sglang-triton"]["median"]
    for k, v in arms.items()
    if k in base and peer[k]["attempts"][-1]["results"]["sglang-triton"]["source"] == "tuned"
]
print("F0 / tuned SGLang (separate trials)", len(valid), geometric_mean(valid))
for w in ["W1", "W4", "W5"]:
    for b in [1, 64, 1024]:
        x = [r for r in read("opening") if r["b"] == b and r["w"] == w]
        print("opening", w, b, {r["stage"]: r["runs"][-1]["A"][1] for r in x})

units = read("units")
print("unit detail", {k: sum(x["detail"][k] for x in units) for k in ["multi", "advanced"]})
for name, rows in [
    ("unit", units),
    ("multi", [x for x in units if x["detail"]["multi"]]),
    ("bitmap/segments", read("segments")),
    ("together/across", read("split")),
    ("forced/together", [dict(x, abba=x["original"]) for x in read("split")]),
]:
    describe(name, rows, lambda x: x["abba"][-1]["A"][1] / x["abba"][-1]["B"][1])
for w in ["W1", "W4", "W5", "all"]:
    splits = [x for x in read("split") if w in ("all", x["w"])]
    for i, placement in enumerate(("together", "across")):
        detail = [x["probes"][i] for x in splits]
        print(
            w,
            placement,
            {k: sum(x[k] for x in detail) for k in ["tiles", "distinct_groups", "concurrent"]},
        )
controls = read("regression")
for seed in [919, 7301]:
    for label in sorted({x["label"] for x in controls}):
        rows = [x for x in controls if x["label"] == label and x["stamp"]["seed"] == seed]
        describe(f"{seed} {label}", rows, lambda x: x["abba"][-1]["A"][1] / x["abba"][-1]["B"][1])
        print(
            seed,
            label,
            "second",
            {
                k: sum(x["second"][k] for x in rows)
                for k in ["moves", "switches", "leases", "moved"]
            },
        )
history = read("handoff")
for p in ["protected", "rotation"]:
    rows = [x for x in history if x["policy"] == p]
    print(
        p,
        "records peak",
        max(x["max_records"] for x in rows),
        "probe/plain",
        median(x["instrumented"] / x["plain"] for x in rows),
    )
    for name, subset in [
        ("all", rows),
        ("small", [x for x in rows if x["b"] <= 4]),
        ("large", [x for x in rows if x["b"] == 1024]),
    ]:
        sums = {
            k: sum(x[k] for x in subset)
            for k in [
                "failures",
                "blocked_frames",
                "units",
                "overlap",
                "edges",
                "math_span_ns",
                "uncovered_ns",
                "pages",
            ]
        }
        print(p, name, sums, "pages/us", geometric_mean(x["pages_per_us"] for x in subset))
        masks = Counter()
        for x in subset:
            masks.update(x["masks_ns"])
        print("mask ns", masks.most_common(5))
    for x in rows:
        if x["w"] == "W1" and x["b"] in (1, 1024):
            print(x["w"], x["b"], p, x["stamp_ns"], x["gap_ns"], x["window_wait_ns"])

print(
    "capture layer, upload invocation, descriptor bytes (medians)",
    median(t for k, v in arms.items() if k in base for t in v["capture_layer_us"]),
    median(v["upload_us"] for k, v in arms.items() if k in base),
    median(v["suffix_bytes"] for k, v in arms.items() if k in base),
)
for k in ("hot", "rotate"):
    describe(
        k + " R/R-fixed",
        [dict(x, abba=x[k]) for x in base.values()],
        lambda x: x["abba"][-1]["A"][1] / x["abba"][-1]["B"][1],
    )

hot = read("hot")
for name in ["f0_f1", "f1_f2"]:
    describe(
        "hot-" + name,
        [dict(x, abba=x[name]) for x in hot],
        lambda x: x["abba"][-1]["B"][1] / x["abba"][-1]["A"][1],
    )
tuned = [x for x in hot if x["peer"][-1]["results"]["sglang-triton"]["source"] == "tuned"]
describe(
    "hot F0 / tuned peer",
    [dict(x, abba=x["f0_f1"]) for x in tuned],
    lambda x: x["abba"][-1]["A"][1] / x["peer"][-1]["results"]["sglang-triton"]["median"],
)
print("hot peer flags", sum(bool(x["peer"][-1]["drift"]) for x in tuned))
for seed in [919, 7301]:
    valid = [r for r in controls if r["stamp"]["seed"] == seed]
    for label in sorted({r["label"] for r in valid}):
        rows = [r for r in valid if r["label"] == label]
        print(
            seed,
            label,
            "by size",
            {
                b: round(
                    geometric_mean(
                        x["abba"][-1]["A"][1] / x["abba"][-1]["B"][1] for x in rows if x["b"] == b
                    ),
                    5,
                )
                for b in sorted({r["b"] for r in rows})
            },
        )

tail = read("tail")
for label in ["rotate", "direct", "migrate", "all"]:
    data = [r for r in tail if r["label"] == label]
    describe("tail " + label, data, lambda x: x["abba"][-1]["A"][1] / x["abba"][-1]["B"][1])
    for w in sorted({x["w"] for x in data}):
        r = [x for x in data if x["w"] == w]
        print(
            "tail",
            w,
            label,
            geometric_mean(x["abba"][-1]["A"][1] / x["abba"][-1]["B"][1] for x in r),
            sum(x["second"]["moved"] for x in r),
        )
    for x in data:
        if x["w"] == "W2" and x["r"] == "hot:8" and x["b"] == 1024:
            print("W2/hot:8/1024", label, x["abba"][-1], x["second"]["moved"])

for kind in ["pages", "nativeK"]:
    r = read(kind)
    for arm in sorted({x["arm"] for x in r}):
        selected = [x for x in r if x["arm"] == arm]
        describe(
            kind + " " + arm, selected, lambda x: x["abba"][-1]["A"][1] / x["abba"][-1]["B"][1]
        )
        if kind == "pages":
            print(
                "placement changes",
                arm,
                sum(x["changed_workers"] for x in selected),
                sum(x["leases"] for x in selected),
            )
