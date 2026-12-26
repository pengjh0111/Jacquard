"""Recompute paired release statistics from native compare.run results."""

import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import geometric_mean

import numpy as np


def read(folder):
    archive = folder / "release.jsonl.gz"
    if archive.exists():
        with gzip.open(archive, "rt") as stream:
            return list(map(json.loads, stream))
    docs = [json.loads(p.read_text()) for p in sorted(folder.glob("W?_*.json"))]
    assert len(docs) == 10
    with gzip.open(archive, "wt") as out:
        for doc in docs:
            print(json.dumps(doc, separators=(",", ":")), file=out)
    return docs


def reduce(folder):
    docs = read(folder)
    assert len(docs) == 10
    assert len({(d["stamp"]["commit"], d["seed"], d["stamp"]["uuid"]) for d in docs}) == 1
    rows = []
    statuses = Counter()
    drift = Counter()
    gpu = []
    admissions = set()
    for d in docs:
        s = d["stamp"]
        assert not s["dirty"] and not s["original"]["dirty"] and d["seed"] == 7301
        assert s["command"] and s["commit"] == "20b3dfd7905f2ccedc4afd38d9ecb53889ddd622"
        assert s["original"]["commit"] == "7043f769e26fe49626d0b33e9bd4ccf0764aa5ac"
        assert not s["gpu"]["other_processes"]
        for method, checks in d["admission"].items():
            if any("error" in c for c in checks):
                admissions.add((d["workload"], method))
        for item in d["rows"]:
            attempts = item["attempts"]
            assert len(attempts) == 1 + bool(attempts[0]["drift"])
            for turn in attempts:
                assert len(turn["clocks"]) == 2
                gpu.extend(t for pair in turn["clocks"] for t in pair)
                for k, v in turn["results"].items():
                    if v.get("graph"):
                        assert len(v["rounds"]) == 2 and 0 < v["p10"] <= v["median"] <= v["p90"]
                        assert (abs(v["rounds"][1] / v["rounds"][0] - 1) > 0.03) == (
                            k in turn["drift"]
                        )
            route, b = item["dist"], item["b"]
            trial = item["attempts"][-1]
            results = trial["results"]
            drift.update(trial["drift"])
            for method in d["admission"]:
                v = results.get(method, {})
                status = (
                    v.get("source", "excluded")
                    if v.get("graph")
                    else ("non-graph" if "median" in v else "excluded")
                )
                statuses[method, status] += 1
            peers = {
                k: r
                for k, r in results.items()
                if not k.startswith("jq-") and r.get("graph") and r["source"] != "untuned"
            }
            assert peers, (d["workload"], route, b)
            name = min(peers, key=lambda k: peers[k]["median"])
            peer = peers[name]
            new, old = results["jq-default"], results["jq-original"]
            assert new["graph"] and old["graph"] and ((route == "natural") == (d["mode"] == "full"))
            for key in [*peers, "jq-default", "jq-original"]:
                assert {c["tokens"] for c in d["admission"][key]} == {8, 64}
                assert all(c["dist"] == "uniform" for c in d["admission"][key])
                assert all("error" not in c for c in d["admission"][key])
                if route == "natural":
                    assert "error" not in item["checks"][key]
                    assert item["checks"][key]["legal"] >= 0.999 * b
            for v in [new, old]:
                assert v["source"] == "default" and set(v["speedups"]) == set(peers)
                assert v["fastest_ratio"] == peer["median"] / v["median"]
            band = "1-4" if b <= 4 else "8" if b == 8 else "16-256" if b <= 256 else "512-1024"
            row = dict(
                commit=s["commit"],
                original=s["original"]["commit"],
                uuid=s["uuid"],
                seed=d["seed"],
                mode=d["mode"],
                dirty=s["dirty"],
                command=s["command"],
                w=d["workload"],
                route=route,
                b=b,
                band=band,
                layers=item["layers"],
                peer=name,
                version=s["versions"][name]["version"],
                source=peer["source"],
                ratio=peer["median"] / new["median"],
                old_over_new=old["median"] / new["median"],
                drift=" ".join(trial["drift"]),
                attempts=len(item["attempts"]),
                effective_bytes=item["traffic"]["sol_bytes"],
                stream_us=item["traffic"]["sol_bytes"] * 1e6 / s["bandwidth_Bps"],
            )
            for prefix, v in [("peer", peer), ("new", new), ("old", old)]:
                for k in ["p10", "median", "p90"]:
                    row[prefix + "_" + k] = v[k]
            rows.append(row)
    expected = {
        (f"W{i}", r, b)
        for i in range(1, 6)
        for r in ["natural", "uniform", "zipf:1.2", "hot:8"]
        for b in [1, 2, 3, 4, 8, 16, 24, 32, 64, 128, 200, 256, 512, 700, 1024]
    }
    assert len(rows) == 300 and {(r["w"], r["route"], r["b"]) for r in rows} == expected
    assert Counter(r["band"] for r in rows) == {"1-4": 80, "8": 20, "16-256": 140, "512-1024": 60}
    assert Counter(r["mode"] for r in rows) == {"full": 75, "experts": 225}
    print("admission exclusions", sorted(admissions))
    print("graph counts by source", sorted(statuses.items()))
    print(
        "retries",
        sum(r["attempts"] > 1 for r in rows),
        "residual",
        sum(bool(r["drift"]) for r in rows),
        drift,
    )
    print(
        "gpu ranges",
        {k: [min(float(t[k]) for t in gpu), max(float(t[k]) for t in gpu)] for k in gpu[0]},
    )
    with (folder / "release.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    rng = np.random.default_rng(7301)
    for group in [
        "all",
        "stable",
        "external",
        "matched-stable",
        "first",
        *sorted({r[k] for r in rows for k in ["band", "route", "w"]}),
    ]:
        subset = [
            r
            for r in rows
            if group == "all"
            or (group == "stable" and not r["drift"])
            or (group == "first" and r["b"] == 1)
            or (
                group == "matched-stable"
                and not (set(r["drift"].split()) & {r["peer"], "jq-default", "jq-original"})
            )
            or (group == "external" and r["route"] != "natural")
            or group in [r["band"], r["route"], r["w"]]
        ]
        if not subset:
            continue
        for key in ["old_over_new", "ratio"]:
            values = np.array([r[key] for r in subset])
            interval = np.percentile(
                np.exp(rng.choice(np.log(values), (3000, len(values))).mean(axis=1)), [2.5, 97.5]
            )
            worst = subset[values.argmin()]
            print(
                group,
                key,
                len(subset),
                geometric_mean(values),
                interval.tolist(),
                int((values >= 1).sum()),
                [
                    int((values > 1.03).sum()),
                    int((abs(values - 1) <= 0.03).sum()),
                    int((values < 0.97).sum()),
                ],
                [worst[k] for k in ("w", "route", "b", key)],
            )
    print(Counter(r["peer"] for r in rows))
    print("rotating layers", sum(r["layers"] for r in rows))
    print(
        "internal legal",
        sum(
            x["checks"]["jq-default"]["legal"]
            for d in docs
            if d["mode"] == "full"
            for x in d["rows"]
        ),
    )
    for key in ["old", "new"]:
        print(key, "/ peer", geometric_mean(r[key + "_median"] / r["peer_median"] for r in rows))
    for key in ["old_over_new", "ratio"]:
        for fn in [min, max]:
            r = fn(rows, key=lambda row: row[key])
            print(
                fn.__name__,
                key,
                [r[k] for k in ["w", "route", "b", "old_median", "new_median", "peer_median", key]],
            )
    for d in docs:
        for row in d["rows"]:
            for method, value in row["checks"].items():
                if "error" in value:
                    print("rejected", d["workload"], row["dist"], row["b"], method, value)


if __name__ == "__main__":
    reduce(Path(sys.argv[1]))
