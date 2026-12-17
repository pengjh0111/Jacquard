"""Audit comparison coverage and render admitted graph and event timings."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean

root = Path(sys.argv[1])
methods = json.loads((root / "env.json").read_text())["selected"]
references = ("jq-default", "jq-manual", "jq-manual-natural")
sizes = {2**i for i in range(11)} | {3, 24, 200, 700}
devices = set()
failures = defaultdict(list)
counts = Counter()


def cells(values):
    print("| " + " | ".join(map(str, values)) + " |")


def header(values):
    cells(values)
    cells(["---"] * len(values))


def timing(data):
    if "median" not in data:
        return "—"
    tag = "" if data["graph"] else "¹"
    return f"{data['median']:.2f}" + tag + ("²" if data["source"] == "untuned" else "")


print("# ABBA comparison\n")
print("Values are microseconds per layer. ¹ marks event timing and ² marks untuned kernels.")
print("Both are excluded from rankings. D and M denote default and route-specific manual.")
print("Speedup divides the fastest eligible baseline by Jacquard latency.")
print("SoL divides latency by the weight streaming bound including IO.")
print("A dash means no eligible result. See the raw JSON for individual errors.\n")

for key in ("W1", "W2", "W3", "W4", "W5"):
    print(f"## {key}\n")
    names = [m for m in methods if key == "W1" or m not in ("jq-m1.5", "jq-m4")]
    header(
        [
            "Route",
            "B",
            *names,
            "Fastest baseline",
            "D speedup",
            "M speedup",
            "D SoL",
            "M SoL",
            "Drift",
        ]
    )
    for mode, dists in [("full", ["natural"]), ("experts", ["uniform", "zipf:1.2", "hot:8"])]:
        data = json.loads((root / f"{key}_{mode}.json").read_text())
        stamp = data["stamp"]
        assert not stamp["dirty"] and data["seed"] == 919
        devices.add(stamp["uuid"])
        assert data["mode"] == mode and data["workload"] == key
        admission = data["admission"]
        assert set(names) == set(admission)
        assert len(data["rows"]) == len(sizes) * len(dists)
        for name, checks in admission.items():
            assert {c["tokens"] for c in checks} == {8, 64}
            if mode == "experts":
                for c in checks:
                    if "error" in c:
                        failures[key, name, "admission"].append(c)
        for dist in dists:
            rows = {r["b"]: r for r in data["rows"] if r["dist"] == dist}
            assert rows.keys() == sizes
            ratios = defaultdict(list)
            for b, row in sorted(rows.items()):
                first, *retry = row["attempts"]
                assert len(retry) == int(bool(first["drift"]))
                final = row["attempts"][-1]
                counts["cases"] += 1
                counts["repeats"] += len(retry)
                counts["drift after repeat"] += int(bool(final["drift"]))
                results = final["results"]
                for m, c in row["checks"].items():
                    if "error" in c:
                        assert m not in results
                        failures[key, m, "validation"].append(c)
                for m, v in results.items():
                    assert all("error" not in c for c in admission[m])
                    if mode == "full" or m.startswith("jq-manual"):
                        assert m in row["checks"]
                    if "error" in v:
                        failures[key, m, "timing"].append(v)
                        continue
                    assert v["p10"] <= v["median"] <= v["p90"]
                    counts[v["source"]] += 1
                    if "fastest_ratio" in v:
                        ratios[m].append(v["fastest_ratio"])
                eligible = {
                    m: v["median"]
                    for m, v in results.items()
                    if m not in references and v.get("graph") and v["source"] != "untuned"
                }
                best = min(eligible, key=eligible.get) if eligible else "—"
                entries = [timing(results.get(m, {})) for m in names]
                for field in ("fastest_ratio", "sol_ratio"):
                    for m in references[:2]:
                        v = results.get(m, {})
                        entries.append(f"{v[field]:.3f}" if field in v else "—")
                cells(
                    [
                        dist,
                        b,
                        *entries[: len(names)],
                        best,
                        *entries[len(names) :],
                        "persistent" if final["drift"] else ("retested" if retry else "—"),
                    ]
                )
            means = rows[max(sizes)]["running_geomean"]
            cells(
                [
                    dist,
                    "GM",
                    *[
                        f"{means[m]['median_us']:.2f} ({means[m]['buckets']})"
                        if m in means
                        else "—"
                        for m in names
                    ],
                    "—",
                    *[
                        f"{geometric_mean(ratios[m]):.3f}" if ratios[m] else "—"
                        for m in references[:2]
                    ],
                    "—",
                    "—",
                    "—",
                ]
            )
    print()
assert len(devices) == 1
print("## Coverage\n")
header(["Metric", "Count"])
for name, count in sorted(counts.items()):
    cells([name, count])
print("\n## Exclusions\n")
header(["Shape", "Method", "Stage", "Count", "First diagnostic"])
for (key, m, stage), items in sorted(failures.items()):
    reason = " ".join(items[0]["error"].split()).replace("|", "/")[:200]
    cells([key, m, stage, len(items), reason])
