"""Validate complete E1 keys, retain attempts and separate graph eligibility."""

import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import geometric_mean, median

here = Path(__file__).resolve().parents[2]
batches = (1, 2, 3, 4, 8, 16, 24, 32, 64, 128, 200, 256, 512, 700, 1024)
dists = ("natural", "uniform", "zipf:1.2", "hot:8")


def table(directory, label="main"):
    archive = directory / f"{label}.jsonl.gz"
    if archive.exists():
        with gzip.open(archive, "rt") as f:
            records = list(map(json.loads, f))
    else:
        records = [json.loads(p.read_text()) for p in sorted(directory.glob("W?_*.json"))]
    old_file = here.parent / "m5.1/experiments/E1/latency.csv"
    with old_file.open() as f:
        old = {
            (r["workload"], r["route"], int(r["b"])): float(r["median_us"])
            for r in csv.DictReader(f)
        }
    assert len(records) == 10 and len(old) == 300
    assert len({(d["stamp"]["uuid"], d["stamp"]["commit"], d["seed"]) for d in records}) == 1
    seen = set()
    rows = []
    for d in records:
        s = d["stamp"]
        assert not s["dirty"] and d["seed"] == 919
        for r in d["rows"]:
            w, route, b = key = (d["workload"], r["dist"], r["b"])
            assert key not in seen and key in old and b in batches and route in dists
            assert (route == "natural") == (d["mode"] == "full")
            seen.add(key)
            trial = r["attempts"][-1]
            candidates = {
                k: m
                for k, m in trial["results"].items()
                if m.get("graph") and m["source"] != "untuned"
            }
            jq = candidates.pop("jq-default")
            assert candidates and all(not k.startswith("jq-") for k in candidates)
            name = min(candidates, key=lambda k: candidates[k]["median"])
            best = candidates[name]
            ratio = best["median"] / jq["median"]
            assert abs(ratio - jq["fastest_ratio"]) < 1e-8
            drift = trial["drift"]
            band = "1-4" if b < 8 else "8" if b == 8 else "16-256" if b <= 256 else "512-1024"
            rows.append(
                dict(
                    commit=s["commit"],
                    gpu=s["uuid"],
                    w=w,
                    route=route,
                    b=b,
                    band=band,
                    layers=r["layers"],
                    jq_p10=jq["p10"],
                    jq_us=jq["median"],
                    jq_p90=jq["p90"],
                    best=name,
                    version=s["versions"][name]["version"],
                    source=best["source"],
                    best_p10=best["p10"],
                    best_us=best["median"],
                    best_p90=best["p90"],
                    ratio=ratio,
                    noise_band=abs(ratio - 1) <= 0.03,
                    historical_ratio=old[key] / jq["median"],
                    effective_bytes=r["traffic"]["sol_bytes"],
                    streaming_us=r["traffic"]["sol_bytes"] * 1e6 / s["bandwidth_Bps"],
                    splits=jq["splits"] if route == "natural" else 0,
                    attempts=len(r["attempts"]),
                    drift=" ".join(drift),
                )
            )
    assert seen == set(old)
    assert Counter(r["band"] for r in rows) == {"1-4": 80, "8": 20, "16-256": 140, "512-1024": 60}
    if not archive.exists():
        with gzip.open(archive, "wt") as f:
            for d in records:
                print(json.dumps(d, separators=(",", ":")), file=f)
    with (directory / f"{label}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    groups = {
        "all": rows,
        "stable": [r for r in rows if not r["drift"]],
        "external": [r for r in rows if r["route"] != "natural"],
    }
    for col in ("band", "route", "w"):
        for value in sorted({r[col] for r in rows}):
            groups[value] = [r for r in rows if r[col] == value]
    with (directory / f"{label}_summary.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "stratum",
                "points",
                "geomean",
                "median",
                "at_least_one",
                "within_3pct",
                "historical_geomean",
                "residual_drift",
            ]
        )
        for name, group in groups.items():
            if not group:
                continue
            ratios = [r["ratio"] for r in group]
            result = [
                name,
                len(group),
                geometric_mean(ratios),
                median(ratios),
                sum(x >= 1 for x in ratios),
                sum(r["noise_band"] for r in group),
                geometric_mean(r["historical_ratio"] for r in group),
                sum(bool(r["drift"]) for r in group),
            ]
            print(*result)
            writer.writerow(result)


if __name__ == "__main__":
    table(Path(sys.argv[1]), *sys.argv[2:])
