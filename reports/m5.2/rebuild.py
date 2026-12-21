"""Validate the M5.2 archives and rebuild the comparison and diagnostic tables."""

import csv
import gzip
import json
import lzma
import sys
from pathlib import Path
from statistics import geometric_mean, median

root = Path(__file__).parent / "results"
expected = {
    (w, r, b)
    for w in ("W1", "W5")
    for r in ("natural", "uniform", "zipf:1.2", "hot:8")
    for b in (1, 4, 16, 64, 256, 1024)
}
expected |= {(w, r, b) for w in ("W2", "W4") for r in ("natural", "hot:8") for b in (1, 64, 1024)}
base = {}
uuid = None
rows = []
for name in (
    "reference",
    "control",
    "opening",
    "tail",
    "selected",
    "controlprice",
    "routed",
    "final",
    "mixed",
):
    path = root / (name + ".jsonl.gz")
    seen = set()
    if name in ("control", "mixed"):
        uuid = None
        base = {}
    with gzip.open(path, "rt") as data:
        for s in data:
            item = json.loads(s)
            stamp = item["stamp"]
            uuid = uuid or stamp["uuid"]
            assert not stamp["dirty"] and uuid == stamp["uuid"]
            point = (item["w"], item["route"], item["b"])
            assert point not in seen
            seen.add(point)
            last = item["runs"][-1]
            us = median((last["A"][1], last["B"][1]))
            if name in ("reference", "control", "mixed"):
                base[point] = us
            a = item["overhead_us"]
            timing = item["timing_ns"]
            rows.append(
                dict(
                    revision=name,
                    commit=stamp["commit"],
                    gpu=uuid,
                    w=point[0],
                    route=point[1],
                    b=point[2],
                    layers=item["layers"],
                    us=us,
                    ratio=base[point] / us if name != "mixed" else None,
                    drift=last["drift"],
                    attempts=len(item["runs"]),
                    bootstrap_us=timing["bootstrap"] / 1000,
                    exit_lag_us=(timing["exit"] - timing["last_notify"]) / 1000,
                    **{
                        key + "_pct": (value / a["plain"] - 1) * 100
                        for key, value in a.items()
                        if key != "plain"
                    },
                    frames=item["schedule"]["compile"]["fragments"]["capacity"],
                    depth=item["schedule"]["compile"]["pool"]["window"],
                    regs=item["resources"]["registers"],
                    moves=item["moves"],
                    leases=item["leases"],
                    mode_changes=item["mode_changes"],
                    first_page=timing["routed_page"] / 1000,
                    first_mma=timing["first_mma"] / 1000,
                    last_mma=timing["last_mma"] / 1000,
                    finish_us=timing["last_finish"] / 1000,
                    counts_page=(timing["routed_page"] - timing["counts"]) / 1000,
                    ready_logits=(item["stamps_ns"][2] - item["stamps_ns"][1]) / 1000,
                    ready_counts=(item["stamps_ns"][3] - item["stamps_ns"][1]) / 1000,
                    ready_checks_per_chain=item["calls"]["54"] / item["calls"]["75"],
                    w2_idle=item["trace"]["w2_idle"],
                    w2_us=item["trace"]["w2_us"],
                    page_ns=item["trace"]["page_ns"],
                    combine=item["trace"]["combine"],
                    pages_per_us=item["trace"]["pages"] / us,
                    **{
                        k + "_hidden": v["hidden"] / v["n"] if v["n"] else None
                        for k, v in item["boundary_ns"].items()
                    },
                    **{
                        k + "_us": v["p50"] / 1000 if v["n"] else None
                        for k, v in item["boundary_ns"].items()
                    },
                    workspace=item["workspace"],
                    max_error=max(item["errors"]),
                )
            )
    assert seen == expected
    core = [x for x in rows if x["revision"] == name and x["w"] in ("W1", "W5")]
    print(
        name,
        len(seen),
        "points, core",
        len(core),
        "drift",
        sum(x["drift"] > 0.03 for x in core),
        "ratio",
        round(geometric_mean(x["ratio"] for x in core), 4) if name != "mixed" else "unpaired",
    )
    for key in (
        "bootstrap_us",
        "exit_lag_us",
        "timestamps_pct",
        "plan_pct",
        "trace_pct",
        "timing_pct",
    ):
        print(key, round(median(x[key] for x in core), 3))
    for key in (
        "moves",
        "first_page",
        "counts_page",
        "combine",
        "w2_idle",
        "ready_checks_per_chain",
        "initial_hidden",
        "later_hidden",
    ):
        print(key, round(median(x[key] for x in core if x[key] is not None), 4))
    print(
        "W1 natural",
        [(x["b"], round(x["us"], 3)) for x in core if x["w"] == "W1" and x["route"] == "natural"],
    )
with (root / "core.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

for name in ("frames", "roles", "final_frames", "final_roles"):
    with gzip.open(root / (name + ".jsonl.gz"), "rt") as f:
        records = list(map(json.loads, f))
    assert (
        len(records) == 54
        and len({(r["stamp"]["commit"], r["stamp"]["uuid"]) for r in records}) == 1
    )
    assert {(r["w"], r["route"], r["b"]) for r in records} == {x for x in expected if x[0] != "W2"}
    data = []
    for r in records:
        assert not r["stamp"]["dirty"]
        point = dict(
            commit=r["stamp"]["commit"],
            gpu=r["stamp"]["uuid"],
            w=r["w"],
            route=r["route"],
            b=r["b"],
        )
        if name.endswith("frames"):
            for key, attempts in r["results"].items():
                res = attempts[-1]
                f1, f2 = (median(x[1] for x in res["arms"][n]) for n in ("1", "2"))
                data.append(
                    dict(
                        **point, case=key, f1=f1, f2=f2, ratio=f1 / f2, drift=res["drift"], extra=0
                    )
                )
        else:
            results = r["attempts"][-1]["result"]
            for base_case, test in (("01", "11"), ("00", "10"), ("10", "11"), ("00", "01")):
                a, c = results[base_case], results[test]
                data.append(
                    dict(
                        **point,
                        case=base_case + "-" + test,
                        off=a["us"][1],
                        on=c["us"][1],
                        ratio=a["us"][1] / c["us"][1],
                        drift=max(a["drift"], c["drift"]),
                        extra=r["traces"][test]["extra"],
                    )
                )
    with (root / (name + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    for case in sorted({r["case"] for r in data}):
        for keys in (("W1", "W5"), ("W4",)):
            group = [r for r in data if r["case"] == case and r["w"] in keys]
            ratios = [r["ratio"] for r in group]
            print(
                name,
                case,
                keys,
                round(geometric_mean(ratios), 5),
                sum(v > 1.03 for v in ratios),
                sum(v < 0.97 for v in ratios),
                sum(r["drift"] > 0.03 for r in group),
                sum(r["extra"] for r in group),
            )

sys.path.insert(0, str(root.parents[1] / "m5.1/diagnosis/D6/replay"))
from experiments.acceptance import summarize as acceptance  # noqa: E402
from experiments.analysis import additional  # noqa: E402
from experiments.main.main_table import table  # noqa: E402
from experiments.path.estimate import run as conditional  # noqa: E402
from model import replay  # noqa: E402

for label in ("intermediate", "main", "release"):
    assert (root / (label + ".jsonl.gz")).is_file()
    table(root, label)
for prefix in ("", "final_", "mixed_"):
    source = root / (prefix + "replay.jsonl.xz")
    trials = []
    with lzma.open(source, "rt") as f:
        for line in f:
            raw = json.loads(line)
            assert not raw["stamp"]["dirty"]
            trials.append(
                dict(
                    commit=raw["stamp"]["commit"], gpu=raw["stamp"]["uuid"], **replay(raw["inputs"])
                )
            )
    with (root / (prefix + "replay.csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=trials[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(trials)
    print(
        "D6",
        prefix,
        len(trials),
        sum(x["eligible"] for x in trials),
        median(abs(x["error"]) for x in trials),
    )
for prefix, label in (("", "main"), ("final_", "release")):
    file = root / (prefix + "admit.jsonl.gz")
    timings = {}
    with (root / (label + ".csv")).open() as f:
        timings = {(r["w"], r["route"], int(r["b"])): r for r in csv.DictReader(f)}
    checks = {}
    with gzip.open(file, "rt") as f:
        for raw in map(json.loads, f):
            stamp = raw["stamp"]
            assert not stamp["dirty"]
            schedule = raw["schedule"]
            c = schedule["compile"]
            predictions = raw["report"]["predictions"]
            for row in raw["rows"]:
                w, r, b = key = raw["w"], row["route"], row["b"]
                assert key not in checks and sum(row["counts"]) == b * schedule["limits"]["top_k"]
                cells = [
                    v
                    for v in predictions
                    if v["tokens"] == b and (r == "natural" or v["route"] == r)
                ]
                # Natural uses the pre-router mean, without the subsequent counts.
                pred = sum(cell["ns"] for cell in cells) / len(cells) / 1000
                components = {
                    k: sum(cell[k] for cell in cells) / len(cells) / 1000
                    for k in cells[0]
                    if k.endswith("_ns") and k not in ("w13_ns", "w2_ns")
                }
                router = next(a for a in c["route"] if a["end"] >= b)
                record = dict(
                    commit=stamp["commit"],
                    gpu=stamp["uuid"],
                    w=w,
                    route=r,
                    b=b,
                    layers=len(row["errors"]),
                    max_abs=max(row["errors"]),
                    workspace=raw["workspace"],
                    regs=raw["kernel"]["resources"]["registers"],
                    smem=raw["kernel"]["smem_bytes"],
                    groups=c["kernel"]["warpgroups"],
                    frames=c["fragments"]["capacity"],
                    depth=c["pool"]["window"],
                    inflight=c["modes"][0]["mma_inflight"],
                    page_k=c["pool"]["page_k"],
                    form=router["form"] if r == "natural" else "external",
                    splits=router["splits"] if r == "natural" else 0,
                    experts=sum(i > 0 for i in row["counts"]),
                    peak=max(row["counts"]),
                    candidate_count=len(raw["report"]["layout_search"]),
                    prediction_us=pred,
                    model_largest=max(components, key=components.get)[:-3],
                    **{col[:-3] + "_us": v for col, v in components.items()},
                    legal_probes=len(raw["report"]["legal_menu"]),
                    estimated_sass=raw["report"]["entries"][0]["sass_bytes"],
                    preissue=schedule["runtime"]["pool"]["preissue"]["depth"],
                    feed=schedule["runtime"]["tables"]["feed"],
                    strategy=schedule["runtime"]["tables"]["strategy"][0]["kind"],
                )
                actual = timings[key]
                assert (
                    actual["commit"] == stamp["commit"]
                    and int(actual["layers"]) == record["layers"]
                )
                record.update(
                    actual_us=float(actual["jq_us"]), error=pred / float(actual["jq_us"]) - 1
                )
                checks[key] = record
    assert len(checks) == 300
    with (root / (prefix + "oracle.csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=next(iter(checks.values())), lineterminator="\n")
        writer.writeheader()
        writer.writerows(checks.values())
    print(
        "oracle",
        prefix,
        len(checks),
        sum(x["layers"] for x in checks.values()),
        max(x["max_abs"] for x in checks.values()),
    )
    # Keep the diagnostic device separate from the timing device.
    joined = []
    for key, row in checks.items():
        entry = timings[key].copy()
        entry["oracle_gpu"] = row["gpu"]
        entry.update({k: v for k, v in row.items() if k not in entry})
        joined.append(entry)
    with (root / (label + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=joined[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(joined)
    values = [r["error"] for r in checks.values()]
    errors = sorted(map(abs, values))
    print(
        "model errors median, p90, max, signed median",
        median(errors),
        errors[269],
        errors[-1],
        median(values),
    )

with gzip.open(root / "paired.jsonl.gz", "rt") as f:
    paired = list(map(json.loads, f))
assert len(paired) == 60 and len({p["stamp"]["uuid"] for p in paired}) == 1
for w in ({"W1", "W5"}, {"W2"}, {"W4"}):
    ratios = []
    for p in paired:
        assert not p["stamp"]["dirty"]
        if p["w"] in w:
            trial = p["runs"][-1]
            ratios.append(trial["A"][1] / trial["B"][1])
    print(
        "handoff",
        sorted(w),
        geometric_mean(ratios),
        min(ratios),
        max(ratios),
        sum(v > 1.03 for v in ratios),
    )
with gzip.open(root / "cold6.jsonl.gz", "rt") as f:
    records = list(map(json.loads, f))
assert len(records) == 19 and all(not s["stamp"]["dirty"] for s in records)
calibrated = records[-1]["rows"]
assert len(calibrated) == 12
for key in ("arrival", "final"):
    g = next(x["group"] for x in records[:-1] if key in x["group"])
    print("P19", key, [g[key]["values"][idx] for idx in (106, 190)])
for key in ("joint", "departure"):
    g = next(x["group"] for x in records[:-1] if key in x["group"])
    print(key, g[key]["values"])
print("P19 validation", len(calibrated), max(x["error"] for x in calibrated))

from experiments.sweep.analyze import summarize, write  # noqa: E402

summarize(root)
for key in ("base0", "routed", "final"):
    with gzip.open(root / (key + "_detail.jsonl.gz"), "rt") as f:
        records = list(map(json.loads, f))
    data = []
    for r in records:
        assert not r["stamp"]["dirty"]
        t = r["timed"]
        p = r["plan"]
        count = t["count"]
        chains = count["75"]
        leases = count["43"]
        calls = count["65"]
        row = dict(
            commit=r["stamp"]["commit"],
            gpu=r["stamp"]["uuid"],
            w=r["w"],
            route=r["route"],
            b=r["b"],
            chains=chains,
            leases=leases,
            calls=calls,
            calls_per_chain=calls / chains,
            ready=count["54"] / chains,
            blocked=count.get("56", 0) / chains,
            window_miss=count.get("40", 0) / leases,
            expand_miss=(count["52"] - count["53"]) / chains,
            issue_lost=count.get("42", 0) / leases,
            reductions=count["32"],
            rounds=count["30"] - 1,
            transfers=p["transfers"],
            last_mma_up=t["phase_end"][0] / 1000,
            last_mma_down=t["phase_end"][1] / 1000,
            last_sum_to_notify=t["last_sum_to_notify"] / 1000,
            stop=t["controller_exit"] / 1000,
            lag=t["exit"] / 1000,
            tail=p["tail_ns"] / 1000,
            active=p["active"],
            last_worker=p["last_worker"],
            full_bytes=p["full_split_bytes"],
            live_bytes=p["active_split_bytes"],
            arrivals=t["arrivals"],
            winners=t["winners"],
            **{name: val["p50"] / 1000 if val else None for name, val in t["ns"].items()},
            **{name: val["p50"] for name, val in r["trace"].items()},
        )
        data.append(row)
    assert len(data) == 60
    write(root / (key + "_detail.csv"), data)
    group = [r for r in data if r["w"] in ("W1", "W5")]
    print(
        key,
        {
            k: round(median(i[k] for i in group if i[k] is not None), 4)
            for k in (
                "calls_per_chain",
                "ready",
                "blocked",
                "window_miss",
                "expand_miss",
                "issue_lost",
                "round",
                "sample",
                "decision",
                "reduce",
                "sleep",
                "receipt",
                "tail",
                "winning_combine",
                "other_combine",
                "table",
                "progress",
                "notify",
                "control",
                "retire",
                "select",
                "pack",
            )
        },
    )
with gzip.open(root / "sources.jsonl.gz", "rt") as f:
    reuse, source = map(json.loads, f)
assert reuse["stamp"] == source["stamp"] and not source["stamp"]["dirty"]
print(
    "reuse",
    [median(x["ns"]["median"] for x in reuse["data"][1:] if x["pass"] == i) for i in range(1, 5)],
)
for x in source["data"][1:]:
    if (
        x["source"] == 0
        and x["depth"] in (2, 3, 4)
        and x["act"] == 1
        and x["rival"] == 0
        and x["mma"]
    ):
        print("source", x["sm"], x["depth"], round(x["bytes"] / median(x["page_ns"]), 3))

with gzip.open(root / "supply.jsonl.gz", "rt") as f:
    observed = list(map(json.loads, f))
assert len(observed) == 54 and {(i["w"], i["route"], i["b"]) for i in observed} == {
    x for x in expected if x[0] != "W2"
}
assert len({(x["stamp"]["commit"], x["stamp"]["uuid"]) for x in observed}) == 1
contrasts = [
    ("fixed", "ready"),
    ("ready", "stream"),
    ("fixed_delegated", "delegated"),
    ("ready", "delegated"),
    ("fixed", "fixed_delegated"),
    ("compute", "auto"),
    ("stream", "auto"),
    ("gather", "auto"),
]
table_rows = []
for x in observed:
    assert not x["stamp"]["dirty"]
    v = x["runs"][-1]["times"]
    tr = x["traces"]
    for left, right in contrasts:
        a, b = v[left], v[right]
        t = tr[right]
        table_rows.append(
            dict(
                commit=x["stamp"]["commit"],
                gpu=x["stamp"]["uuid"],
                w=x["w"],
                b=x["b"],
                route=x["route"],
                contrast=left + "-" + right,
                first=a["us"][1],
                second=b["us"][1],
                ratio=a["us"][1] / b["us"][1],
                drift=max(a["drift"], b["drift"]),
                changes=t["changes"],
                feeds=t["kinds"]["4"][0],
                extra=t["extra"],
                multi=t["multi"],
                page_ns=t["page_ns"],
                idle=t["idle"],
            )
        )
write(root / "supply.csv", table_rows)
for left, right in contrasts:
    g = [r for r in table_rows if r["contrast"] == left + "-" + right and r["w"] != "W4"]
    print(
        left,
        right,
        round(geometric_mean(r["ratio"] for r in g), 5),
        sum(r["ratio"] > 1.03 for r in g),
        sum(r["ratio"] < 0.97 for r in g),
        sum(r["drift"] > 0.03 for r in g),
        sum(r["changes"] for r in g),
        sum(r["feeds"] for r in g),
        sum(r["extra"] for r in g),
        median(r["multi"] for r in g),
    )

with gzip.open(root / "prefixes.jsonl.gz", "rt") as f:
    probes = list(map(json.loads, f))
assert len(probes) == 45
stages = ("empty", "bank", "route", "bootstrap", "pack")
for w in ("W1", "W5", "W4"):
    for b in (1, 64, 1024):
        group = {x["stage"]: x for x in probes if x["w"] == w and x["b"] == b}
        print(
            "prefix",
            w,
            b,
            [round(median(group[n]["runs"][-1][k][1] for k in ("A", "B")), 3) for n in stages],
        )

with gzip.open(root / "bitwise.jsonl.gz", "rt") as f:
    equal = list(map(json.loads, f))
assert len(equal) == len({(x["w"], x["route"], x["b"]) for x in equal}) == 300
assert all(
    x["bits_equal"] and not x["stamp"]["dirty"] and not x["reference"]["dirty"] for x in equal
)
print("cuts", len(equal), sum(x["leases"] for x in equal), sum(x["layers"] for x in equal))

for k in ("vllm", "vllm6"):
    record = json.loads((root / f"{k}.json").read_text())
    assert not record["dirty"]
    on, off = (record["runs"][x] for x in ("run1", "run0"))
    events = [event for r in on for event in r["expert_events_ns"] if event[0] == "jq_moe"]
    print(
        k,
        "hits",
        len(events),
        "graph",
        sum(bool(x[3]) for x in events),
        "kernel p50 us",
        median(x[2] for x in events) / 1000,
        "oracle",
        max(x["max_abs"] for worker in record["oracle"] for x in worker),
    )
    assert len(events) == 48 and all(r["kernel_counts"].get("fused_moe_kernel", 0) == 0 for r in on)
    for a, b in zip(on, off, strict=True):
        for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"], strict=True)):
            if x != y:
                print("diverged", a["batch"], i, x, y)

with gzip.open(root / "skew.jsonl.gz", "rt") as f:
    holdout = list(map(json.loads, f))
assert len(holdout) == 24 and len({x["stamp"]["uuid"] for x in holdout}) == 1
skew = []
for x in holdout:
    assert not x["stamp"]["dirty"]
    scores = x["runs"][-1]["results"]
    best = min(scores, key=lambda k: scores[k]["us"][1])
    auto = scores["selected"]["us"][1]
    for name, metrics in scores.items():
        t = x["diagnostic"][name]
        skew.append(
            dict(
                commit=x["stamp"]["commit"],
                gpu=x["stamp"]["uuid"],
                w=x["w"],
                b=x["b"],
                concentrated=x["concentrated"],
                pairs=sum(x["counts"]),
                peak=max(x["counts"]),
                active=sum(i > 0 for i in x["counts"]),
                choice=name,
                us=metrics["us"][1],
                drift=metrics["drift"],
                best=best,
                regret=auto / scores[best]["us"][1] - 1,
                leases=t["leases"],
                moves=t["moves"],
                w13_finish=t["end_ns"][0] / 1000,
                w2_finish=t["end_ns"][1] / 1000,
                tail=t["tail_ns"] / 1000,
                bitwise=t["bitwise"],
                max_abs=t["error"],
            )
        )
write(root / "skew.csv", skew)
chosen = [x for x in skew if x["choice"] == "selected"]
regret = sorted(x["regret"] for x in chosen)
print(
    "skew",
    len(chosen),
    regret.count(0),
    sum(x <= 0.03 for x in regret),
    median(regret),
    regret[21],
    max(regret),
    sum(x["drift"] > 0.03 for x in skew),
)
for key in ("withdraw", "entry", "decode", "counters", "capst", "pairwide"):
    with gzip.open(root / f"{key}.jsonl.gz", "rt") as f:
        points = list(map(json.loads, f))
    rows = []
    for x in points:
        assert not x["stamp"]["dirty"]
        if "rejected" in x or "error" in x:
            print(key, "rejected", x["w"], x.get("case", x.get("name")), x.get("mode"))
            continue
        t = x["runs"][-1]
        rows.append(
            dict(
                commit=x["stamp"]["commit"],
                gpu=x["stamp"]["uuid"],
                w=x.get("w", "W1"),
                route=x["route"],
                b=x["b"],
                case=x.get("case", x.get("name")),
                control=t["A"][1],
                test=t["B"][1],
                ratio=t["A"][1] / t["B"][1],
                drift=t["drift"],
                max_abs=x.get("max_error", x.get("max_abs")),
            )
        )
    if rows:
        write(root / (key + ".csv"), rows)
    for case in sorted({r["case"] for r in rows}):
        g = [r for r in rows if r["case"] == case]
        print(
            case,
            len(g),
            geometric_mean(x["ratio"] for x in g),
            sum(x["drift"] > 0.03 for x in g),
            min(x["ratio"] for x in g),
            max(x["ratio"] for x in g),
        )
additional(root, expected)
conditional(root)
acceptance(root)
