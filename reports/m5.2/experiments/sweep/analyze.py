"""Normalize paired trials and report regret against measured alternatives only."""

import csv
import gzip
import json
from collections import Counter, defaultdict
from statistics import geometric_mean, median


def write(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(root):
    with gzip.open(root / "grid.jsonl.gz", "rt") as f:
        raw = list(map(json.loads, f))
    assert len({(r["stamp"]["uuid"], r["stamp"]["commit"]) for r in raw}) == 1
    rows = []
    trials = defaultdict(list)
    rejected = []
    for r in raw:
        stamp = r["stamp"]
        assert not stamp["dirty"]
        point = dict(commit=stamp["commit"], gpu=stamp["uuid"], w=r["w"], mode=r["mode"])
        name = r["name"]
        if "error" in r:
            rejected.append(dict(**point, choice=name, error=r["error"].strip().splitlines()[-1]))
            continue
        study = "split" if r["minimum"] else "route" if name.startswith(("gemv", "mma")) else "tile"
        t = r["runs"][-1]
        ratio = t["A"][1] / t["B"][1]
        c = r["schedule"]["compile"]
        label = f"{r['minimum']}/{c['kernel']['max_parts']}" if study == "split" else name
        m = r.get("milestones")
        row = dict(
            **point,
            study=study,
            route=r["route"],
            b=r["b"],
            choice=label,
            default=t["A"][1],
            test=t["B"][1],
            ratio=ratio,
            drift=t["drift"],
            minimum=r["minimum"],
            max_parts=c["kernel"]["max_parts"],
            actual_max=r["parts"],
            leases=r["leases"],
            moves=r["moves"],
            groups=c["kernel"]["warpgroups"],
            frames=c["fragments"]["capacity"],
            k=c["pool"]["page_k"],
            depth=c["pool"]["window"],
            regs=r["resources"]["registers"],
            bitwise=r["bitwise"],
            max_abs=r["max_error"],
            logits_us=(m[2] - m[1]) / 1000 if m else None,
            counts_us=(m[3] - m[1]) / 1000 if m else None,
            tail=m[5] if m else None,
            changed_ids=r.get("changed_ids"),
            choices=r.get("choices"),
            max_weight_error=r.get("max_weight_error"),
        )
        rows.append(row)
        trials[study, r["w"], r["route"], r["b"]].append(row)
    assert Counter(r["study"] for r in rows) == dict(route=144, split=240, tile=60)
    assert Counter(r["choice"] for r in rejected) == dict(pair=5, gemv16=3, mma16=3)
    write(root / "sweep.csv", rows)
    write(root / "rejected.csv", rejected)
    oracle = []
    for (study, w, route, b), options in sorted(trials.items()):
        labels = {o["choice"] for o in options}
        assert len(options) == len(labels) == dict(split=15, route=8, tile=4)[study]
        selected = options[0]
        if study == "split":
            # Same min and max parts as default. Keep this repeat for drift only.
            options = [o for o in options if o["choice"] != "7/2"]
        best = max(options, key=lambda o: o["ratio"])
        logit = min(options, key=lambda o: o["logits_us"]) if study == "route" else None
        oracle.append(
            dict(
                commit=selected["commit"],
                gpu=selected["gpu"],
                study=study,
                w=w,
                route=route,
                b=b,
                forced_best=best["choice"],
                best_ratio=best["ratio"],
                regret=max(0, best["ratio"] - 1),
                drift=best["drift"],
                fastest_logits=logit["choice"] if logit else None,
                logits_us=logit["logits_us"] if logit else None,
                leases=best["leases"],
                parts=best["actual_max"],
            )
        )
    write(root / "menus.csv", oracle)
    for study in ("route", "split", "tile"):
        samples = [r for r in rows if r["study"] == study]
        g = [r for r in oracle if r["study"] == study]
        scores = sorted(r["regret"] for r in g)
        print(
            study,
            "forced, drift, top1, within 3%, regret p50/p90/max",
            len(samples),
            sum(x["drift"] > 0.03 for x in samples),
            scores.count(0),
            sum(x <= 0.03 for x in scores),
            median(scores),
            scores[int(len(scores) * 0.9)],
            scores[-1],
            Counter(x["forced_best"] for x in g),
        )
        if study == "route":
            print(
                "changed",
                sum(x["changed_ids"] for x in samples),
                sum(x["choices"] for x in samples),
                max(x["max_weight_error"] for x in samples),
            )
        for label in sorted({r["choice"] for r in samples}):
            group = [r for r in samples if r["choice"] == label]
            print(
                label,
                round(geometric_mean(r["ratio"] for r in group), 4),
                median(x["leases"] for x in group),
                sum(r["bitwise"] for r in group),
            )
