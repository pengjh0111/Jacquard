"""Build matched contrasts, observer counts and local SSE latency summaries."""

import csv
import gzip
import json
from collections import Counter
from itertools import product
from statistics import geometric_mean, median

import numpy as np


def read(root, name):
    with gzip.open(root / f"{name}.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    stamps = [v.get("stamp", v) for v in rows]
    assert all(not v["dirty"] for v in stamps)
    assert len({(v["commit"], v["uuid"]) for v in stamps}) == 1
    return rows


def write(root, name, rows):
    with (root / f"{name}.csv").open("w") as f:
        out = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def point(x):
    return dict(
        commit=x["stamp"]["commit"], gpu=x["stamp"]["uuid"], w=x["w"], route=x["route"], b=x["b"]
    )


def cross(root):
    xs = read(root, "cross")
    assert len(xs) == 16 and {(x["w"], x["route"], x["b"]) for x in xs} == set(
        product(("W1", "W5"), ("uniform", "zipf:1.2"), (1, 16, 256, 1024))
    )
    contrasts = []
    for f, role, m in product("12", "FRB", "01"):
        case = f + role + m
        if f == "1":
            contrasts.append((case, "2" + role + m))
        if role != "B":
            contrasts.append((case, f + ("R" if role == "F" else "B") + m))
        if m == "0":
            contrasts.append((case, f + role + "1"))
    rows = []
    for a, b in contrasts:
        group = []
        for x in xs:
            scores = x["runs"][-1]["results"]
            u, v = scores[a], scores[b]
            ratio = u["us"][1] / v["us"][1]
            group.append(
                dict(
                    **point(x),
                    first=a,
                    second=b,
                    first_us=u["us"][1],
                    second_us=v["us"][1],
                    ratio=ratio,
                    drift=max(u["drift"], v["drift"]),
                )
            )
        print(
            "cross",
            a,
            b,
            round(geometric_mean(v["ratio"] for v in group), 5),
            sum(v["ratio"] > 1.03 for v in group),
            sum(v["ratio"] < 0.97 for v in group),
            sum(v["drift"] > 0.03 for v in group),
        )
        rows.extend(group)
    write(root, "cross", rows)


def contention(root, expected):
    data = read(root, "contention")
    assert len(data) == 48 and {(x["w"], x["route"], x["b"]) for x in data} == {
        k for k in expected if k[0] in ("W1", "W5")
    }
    rows = []
    for x in data:
        n = x["counts"]
        chains = n[75]
        assert n[43] == n[44] == n[47] == n[117] and n[107] >= n[108]
        v = x["values"]
        rows.append(
            dict(
                **point(x),
                overhead=x["observed"] / x["plain"] - 1,
                chains=chains,
                leases=n[43],
                success_per_chain=n[100] / chains,
                miss_per_chain=n[101] / chains,
                contention=n[101] / (n[100] + n[101]),
                hidden_per_chain=n[102] / chains,
                pack_per_chain=n[103] / chains,
                direct_wait_ns=v["104"]["pct"][1],
                direct_retries=v["105"]["pct"][1],
                regroup_p50_ns=v["106"]["pct"][1],
                regroup_p99_ns=v["106"]["pct"][3],
                borrow=n[108],
                attempts=n[107],
                fraction=n[108] / n[107] if n[107] else None,
                arrivals=v["109"]["total"],
                grant_calls=n[111],
                grant_cas=n[115],
                issue_calls=n[112] / n[43],
                issue_cas=n[116] / n[43],
                complete_cas=n[117] / n[43],
                move_batches=n[118],
                nonempty_moves=v.get("119", {}).get("positive", 0),
            )
        )
    write(root, "contention", rows)
    for k in list(rows[0])[5:]:
        print("locks", k, median(x[k] for x in rows if x[k] is not None))
    for k in ("attempts", "borrow", "grant_calls", "grant_cas", "move_batches", "nonempty_moves"):
        print("total", k, sum(x[k] for x in rows))


def stream(root):
    rows = []
    sequences = set()
    for name in ("stream", "stream_retry"):
        xs = read(root, name)
        assert [v["arm"] for v in xs] == ["A0", "B0", "B1", "A1"]
        assert all(v["payload"] == xs[0]["payload"] for v in xs)
        for x in xs:
            assert len(x["trials"]) == 50 and len(x["warmups"]) == 5
            for t in x["trials"]:
                assert len(t["ids"]) == len(t["receipt_ns"]) == 6
                sequences.add(tuple(t["ids"]))
        assert len(sequences) == 1, "Different generated sequences require separate work accounting"
        for arm in ("A0", "B0", "B1", "A1", "A", "B"):
            trials = [t for x in xs if x["arm"].startswith(arm) for t in x["trials"]]
            events = np.array([t["receipt_ns"] for t in trials]) / 1e6
            gaps = np.diff(events, axis=1)
            assert np.min(gaps) > 0
            s = dict(
                commit=xs[0]["commit"],
                gpu=xs[0]["uuid"],
                attempt=name,
                arm=arm,
                requests=len(trials),
                tokens_per_s=len(trials) * 6e9 / sum(t["total_ns"] for t in trials),
            )
            for k, values in (("ttft", events[:, 0]), ("itl", gaps), ("tpot", gaps.mean(axis=1))):
                s[k + "_p50_ms"], s[k + "_p95_ms"] = np.percentile(values, [50, 95])
            rows.append(s)
            print("stream", name, arm, *[round(i, 4) for i in list(s.values())[5:]])
    write(root, "stream", rows)


def additional(root, expected):
    readiness(root)
    decode_steps(root)
    joint(root)
    boundaries(root)
    deployment(root)
    page_wait(root)
    storage(root)
    extra_worker(root, expected)
    revisions(root)
    ranking(root)
    windows(root)
    block(root)
    stages(root)
    router(root)
    stress(root)
    tokenpair(root)
    cross(root)
    contention(root, expected)
    stream(root)


def stages(root):
    data = read(root, "stages")
    assert len(data) == 9 and len({(x["w"], x["b"]) for x in data}) == 9
    rows = []
    for x in data:
        assert len(x["jobs"]) == x["bounds"][-1] == x["header"][-2]
        assert x["bytes"] == sum(j[4] * (128 + j[5]) * 64 * 2 for j in x["jobs"])
        for i, k in enumerate(("supply", "mma", "finish")):
            a, z = x["samples"][i], x["samples"][5 - i]
            assert a["stage"] == z["stage"] == i
            rows.append(
                dict(
                    **point(x),
                    stage=k,
                    registers=a["registers"],
                    local=a["local"],
                    chains=len(x["jobs"]),
                    shared_excluded=x["excluded"],
                    pages=x["pages"],
                    payload=x["bytes"],
                    us=median(a["us"] + z["us"]),
                    drift=abs(median(a["us"]) / median(z["us"]) - 1),
                )
            )
    write(root, "stages", rows)
    for row in rows[::3]:
        print(
            "stages",
            row["w"],
            row["b"],
            row["chains"],
            row["pages"],
            [round(v["us"], 3) for v in rows if (v["w"], v["b"]) == (row["w"], row["b"])],
        )
    print("stages maximum drift", max(x["drift"] for x in rows))


def router(root):
    rows = []
    for x in read(root, "substeps"):
        s = x["samples"]
        assert len(s) == 3
        fields = {
            k + "_us": median(i[k][1] for i in s) / 1000 for k in s[0] if isinstance(s[0][k], list)
        }
        rows.append(
            dict(
                commit=x["stamp"]["commit"],
                gpu=x["stamp"]["uuid"],
                w=x["w"],
                b=x["b"],
                layout=x["layout"],
                form=x["route"]["form"],
                splits=x["route"]["splits"],
                active_warps=s[0]["busy_warps"],
                overhead=x["observed"] / x["plain"] - 1,
                **fields,
            )
        )
    assert len(rows) == len({(x["w"], x["b"], x["layout"]) for x in rows}) == 162
    write(root, "substeps", rows)
    print("router observer", median(v["overhead"] for v in rows))


def stress(root):
    poisoned = read(root, "poison")
    assert len(poisoned) == len({(x["w"], x["layout"], x["b"]) for x in poisoned}) == 108
    assert all(x["bitwise"] for x in poisoned)
    print(
        "stress",
        max(x["max_abs"] for x in poisoned),
        {k: sum(x[k] for x in poisoned) for k in ("splits", "leases", "moves", "modes", "replays")},
    )
    op = json.loads((root / "opcheck.json").read_text())
    assert not op["stamp"]["dirty"] and len(op["results"]) == 2
    assert all(set(v["checks"].values()) == {"SUCCESS"} for v in op["results"])


def tokenpair(root):
    records = read(root, "tokenpair")
    assert len(records) == 15 and len({(x["w"], x["route"], x["b"]) for x in records}) == 15
    rows = []
    for x in records:
        s = x["runs"][-1]
        t = x["paired"][-1]
        p = x["plans"]
        assert all(
            r["registers"] > 0
            and r["stack_bytes"] == r["spill_store_bytes"] == r["spill_load_bytes"] == 0
            for r in [x["resources"]]
        )
        rows.append(
            dict(
                **point(x),
                default=s["A"][1],
                token_pair=s["B"][1],
                ratio=s["A"][1] / s["B"][1],
                row_pair=t["A"][1],
                matched_token=t["B"][1],
                matched_ratio=t["A"][1] / t["B"][1],
                drift=max(s["drift"], t["drift"]),
                byte_ratio=p["tokenpair"]["weight"] / p["L0"]["weight"],
                max_abs=x["max_abs"],
                equal=all(v for k, v in p["tokenpair"].items() if k.startswith("equal_")),
                **{
                    k + "_" + metric: m[metric]
                    for k, m in p.items()
                    for metric in ("pages", "weight", "units")
                },
            )
        )
    write(root, "tokenpair", rows)
    print(
        "token pair",
        geometric_mean(x["ratio"] for x in rows),
        geometric_mean(x["matched_ratio"] for x in rows),
        max(x["ratio"] for x in rows),
        sum(x["drift"] > 0.03 for x in rows),
        sum(x["equal"] for x in rows),
        max(x["max_abs"] for x in rows),
    )


def block(root):
    data = read(root, "block")
    assert [x["arm"] for x in data] == ["A0", "B0", "B1", "A1"]
    rows = []
    for group in zip(*(x["rows"] for x in data), strict=True):
        assert all(x["ids"] == group[0]["ids"] for x in group)
        for path, indices in (("native", (0, 3)), ("jacquard", (1, 2))):
            x, y = [group[i] for i in indices]
            row = dict(
                commit=data[0]["commit"],
                gpu=data[0]["uuid"],
                b=x["b"],
                method=path,
                max_abs=max(x["errors"] + y["errors"]),
            )
            for k in ("copy", "route", "block", "expert"):
                a, c = (v[k]["us"] if k in v else [] for v in (x, y))
                row[k + "_us"] = median(a + c) if a else None
                row[k + "_drift"] = abs(median(a) / median(c) - 1) if a else None
            print(
                "block",
                *[round(i, 4) if isinstance(i, float) else i for i in list(row.values())[2:]],
            )
            rows.append(row)
    write(root, "block", rows)


def ranking(root):
    from itertools import combinations

    models = read(root, "ranking")
    by_choice = {(r["w"], r["mode"], r["choice"]): r for r in models}
    assert len(by_choice) == len(models) == 51
    with (root / "sweep.csv").open() as f:
        measurements = list(csv.DictReader(f))
    groups = {}
    for x in measurements:
        if x["study"] == "split":
            continue
        b = int(x["b"])
        g = groups.setdefault((x["study"], x["w"], x["route"], b), {})
        for k in ("L0", x["choice"]):
            model = by_choice[x["w"], x["mode"], k]
            pred = [
                m["ns"]
                for m in model["estimates"]
                if m["tokens"] == b and (x["mode"] == "internal" or m["route"] == x["route"])
            ]
            assert len(pred) == (3 if x["mode"] == "internal" else 1)
            g[k] = (sum(pred) / len(pred) / 1000, 1 if k == "L0" else 1 / float(x["ratio"]))
    rows = []
    for (study, w, r, b), g in groups.items():
        y = min(g, key=lambda k: g[k][0])
        m = min(g, key=lambda k: g[k][1])
        comparable = correct = tie = 0
        for a, c in combinations(g.values(), 2):
            product_sign = (a[0] - c[0]) * (a[1] - c[1])
            if not product_sign:
                tie += 1
            else:
                comparable += 1
                correct += int(product_sign > 0)
        for k, (estimate, ratio) in g.items():
            rows.append(
                dict(
                    commit=models[0]["stamp"]["commit"],
                    gpu=models[0]["stamp"]["uuid"],
                    study=study,
                    w=w,
                    route=r,
                    b=b,
                    name=k,
                    predicted_us=estimate,
                    relative_us=ratio,
                    predicted_best=y,
                    observed_best=m,
                    correct=correct,
                    comparable=comparable,
                    tie=tie,
                    regret=g[y][1] / g[m][1] - 1,
                )
            )
    write(root, "ranking", rows)
    for study in ("route", "tile"):
        g = [x for x in rows if x["name"] == "L0" and x["study"] == study]
        print(
            "ranking",
            study,
            len(g),
            sum(v["predicted_best"] == v["observed_best"] for v in g),
            *[sum(v[k] for v in g) for k in ("correct", "comparable", "tie")],
            median(v["regret"] for v in g),
            max(v["regret"] for v in g),
        )
    print(
        "compile",
        len(models),
        min(v["ptxas_ms"] for v in models),
        max(v["ptxas_ms"] for v in models),
        min(v["cubin_bytes"] for v in models),
        max(v["cubin_bytes"] for v in models),
    )


def windows(root):
    samples = read(root, "windows") + read(root, "expanded")
    assert len({x["stamp"]["uuid"] for x in samples}) == 1
    reject = [x for x in samples if "error" in x]
    assert len(reject) == 8 and all("outside [1, 2]" in x["error"] for x in reject)
    rows = []
    for x in samples:
        if "error" in x:
            continue
        s = x["runs"][-1]
        rows.append(
            dict(
                **point(x),
                depth=x["d"],
                inflight=x["p"],
                prime=x["lead"],
                reference=s["A"][1],
                test=s["B"][1],
                ratio=s["A"][1] / s["B"][1],
                drift=s["drift"],
                smem=x["smem"],
                regs=x["resources"]["registers"],
            )
        )
    assert (
        len(rows)
        == len({(x["w"], x["route"], x["b"], x["depth"], x["inflight"], x["prime"]) for x in rows})
        == 608
    )
    write(root, "windows", rows)
    for d in (2, 3, 4):
        for p in range(d):
            runs = [x for x in rows if x["depth"] == d and x["inflight"] == p]
            print(
                "window",
                d,
                p,
                sorted({x["smem"] for x in runs}),
                [
                    round(geometric_mean(x["ratio"] for x in runs if x["prime"] == i), 4)
                    for i in range(d + 1)
                ],
                sum(x["drift"] > 0.03 for x in runs),
            )


def storage(root):
    rows = []
    for x in read(root, "storage"):
        stamp = x.pop("stamp")
        assert x["total"] <= x["allocated"] == x["kernel_bytes"]
        assert x["union_offset"] + max(x["control"], x["worker"]) <= x["total"]
        assert x["page_offset"] + x["pages"] + x["resident"] <= x["worker"]
        rows.append(dict(commit=stamp["commit"], gpu=stamp["uuid"], **x))
    assert len(rows) == len({(x["w"], x["mode"]) for x in rows}) == 10
    write(root, "storage", rows)


def extra_worker(root, expected):
    samples = read(root, "extra_worker")
    assert len(samples) == 54 and {(x["w"], x["route"], x["b"]) for x in samples} == {
        k for k in expected if k[0] != "W2"
    }
    rows = []
    for x in samples:
        a, b = x["plans"]
        assert b["workers"] == a["workers"] + 1
        c, d = (p["schedule"]["compile"] for p in (a, b))
        changed = [k for k in c if c[k] != d[k] and k != "controllers"]
        r = x["runs"][-1]
        rows.append(
            dict(
                **point(x),
                control=r["A"][1],
                extra_worker=r["B"][1],
                ratio=r["A"][1] / r["B"][1],
                drift=r["drift"],
                leases_a=a["leases"],
                leases_b=b["leases"],
                parts_a=a["parts"],
                parts_b=b["parts"],
                max_abs=max(a["max_abs"], b["max_abs"]),
                equal=x["equal"],
                layout=" ".join(changed),
            )
        )
    write(root, "extra_worker", rows)
    for shape in (("W1", "W5"), ("W4",)):
        g = [r for r in rows if r["w"] in shape]
        print(
            "extra worker",
            shape,
            geometric_mean(x["ratio"] for x in g),
            sum(x["ratio"] > 1.03 for x in g),
            sum(x["ratio"] < 0.97 for x in g),
            sum(x["drift"] > 0.03 for x in g),
            sum(x["equal"] for x in g),
            sum(x["leases_a"] != x["leases_b"] for x in g),
            set(x["layout"] for x in g),
        )


def revisions(root):
    data = read(root, "revisions")
    with (root / "release.csv").open() as f:
        base = {(x["w"], x["route"], int(x["b"])): x for x in csv.DictReader(f)}
    rows = []
    for x in data:
        t = x["runs"][-1]
        y = base.pop((x["w"], x["route"], x["b"]))
        assert x["previous"].startswith("76c16aa") and x["stamp"]["commit"] == y["commit"]
        assert x["layers"] == int(y["layers"]) and x["stamp"]["seed"] == 919
        rows.append(
            dict(
                **point(x),
                band=y["band"],
                previous=x["previous"],
                layers=x["layers"],
                old_us=t["A"][1],
                new_us=t["B"][1],
                ratio=t["A"][1] / t["B"][1],
                old_error=x["errors"][0],
                new_error=x["errors"][1],
                attempts=len(x["runs"]),
                drift=t["drift"],
            )
        )
    assert len(rows) == 300 and not base
    write(root, "revisions", rows)
    groups = {
        "all": rows,
        "stable": [x for x in rows if x["drift"] <= 0.03],
        "external": [x for x in rows if x["route"] != "natural"],
    }
    for field in ("band", "route", "w"):
        for value in sorted({x[field] for x in rows}):
            groups[value] = [x for x in rows if x[field] == value]
    summary = []
    for label, g in groups.items():
        ratios = [x["ratio"] for x in g]
        result = dict(
            stratum=label,
            points=len(g),
            geomean=geometric_mean(ratios),
            median=median(ratios),
            minimum=min(ratios),
            maximum=max(ratios),
            at_least_one=sum(v >= 1 for v in ratios),
            within_3pct=sum(abs(v - 1) <= 0.03 for v in ratios),
            retried=sum(x["attempts"] > 1 for x in g),
            residual_drift=sum(x["drift"] > 0.03 for x in g),
        )
        summary.append(result)
        print("revisions", *result.values())
    write(root, "revisions_summary", summary)


def deployment(root):
    for name, count in (("drops", 5), ("memcheck", 1)):
        samples = read(root, name)
        assert len(samples) == 48 and all(x["equal"] and len(x["cases"]) == count for x in samples)
        print(name, len(samples) * count, max(x["max_abs"] for x in samples))
    assert "ERROR SUMMARY: 0 errors" in (root / "memcheck.log").read_text()
    retention = json.loads((root / "retention.json").read_text())
    layers = retention["layers"]
    assert not retention["stamp"]["dirty"] and [x["slot"] for x in layers] == list(range(48))
    assert sum(x["change"] for x in layers) == retention["retained"]
    print(
        "48 layers",
        retention["original"],
        retention["engine"],
        retention["retained"],
        max(x["peak"] for x in layers),
        sum(x["seconds"] for x in layers),
        max(x["error"] for x in layers),
        median(retention["rotation_ms"]),
    )
    data = json.loads((root / "vllm6.json").read_text())
    assert not data["dirty"]
    print("expert oracle", max(x["max_abs"] for group in data["oracle"] for x in group))
    for name in ("run0", "run1"):
        rows = data["runs"][name]
        kernels = [e for x in rows for e in x["expert_events_ns"]]
        assert [x["batch"] for x in rows] == [1, 3, 2, 1]
        for kind in ("jq_moe", "topkGatingSoftmax", "fused_moe_kernel", "moe_sum_kernel"):
            times = [e for e in kernels if e[0] == kind]
            assert len(times) == sum(x["kernel_counts"].get(kind, 0) for x in rows)
            if kind == "jq_moe":
                assert len(times) == (48 if name == "run1" else 0)
            if times:
                print(
                    name,
                    kind,
                    len(times),
                    sum(bool(t[3]) for t in times),
                    median(t[2] for t in times) / 1000,
                )
    divergences = [
        (a, b)
        for u, v in zip(data["runs"]["run0"], data["runs"]["run1"], strict=True)
        for a, b in zip(u["tokens"], v["tokens"], strict=True)
        if a != b
    ]
    print("generation divergences", divergences)
    paired = json.loads((root / "teacher.json").read_text())
    assert not paired["dirty"]
    rows = paired["rows"]
    assert all(x["ids"] == y["ids"] for x, y in zip(rows, paired["native"]["rows"], strict=True))
    print(
        "teacher",
        len(rows),
        sum(x["next"] != y["next"] for x, y in zip(rows, paired["native"]["rows"], strict=True)),
        [max(x[k]["max_abs"] for x in rows) for k in ("mlp0", "mlp1", "hidden", "logits")],
        sum(x["changed"] for x in rows),
        sum(len(x["ids"]) for x in rows),
    )


def page_wait(root):
    rows = []
    for x in read(root, "page_wait"):
        s = x["samples"]
        assert len(s) == 3
        fields = {
            k + "_ns": median(a[k]["pct"][1] for a in s) for k in s[0] if isinstance(s[0][k], dict)
        }
        rows.append(
            dict(
                **point(x),
                layout=x["layout"],
                plain=x["plain"],
                observed=x["observed"],
                overhead=x["observed"] / x["plain"] - 1,
                max_abs=x["max_abs"],
                **fields,
                **x["resources"],
            )
        )
    assert len(rows) == len({(x["w"], x["route"], x["b"], x["layout"]) for x in rows}) == 45
    write(root, "page_wait", rows)
    for case in ("L0", "pairwide", "tokenpair"):
        group = [x for x in rows if x["layout"] == case]
        print(
            "wait",
            case,
            median(x["overhead"] for x in group),
            {k: median(x[k] for x in group) for k in group[0] if k.endswith("_ns")},
            max(x["spill_store_bytes"] for x in group),
        )


def joint(root):
    device, *records = read(root, "joint")
    assert device["record"] == "device"
    rows = []
    for x in records:
        samples = x["page_ns"]
        assert len(samples) == 30 and x["local_bytes"] == 0 and x["bytes"] == 16384
        rows.append(
            dict(
                commit=x["stamp"]["commit"],
                gpu=x["stamp"]["uuid"],
                sm=x["sm"],
                depth=x["depth"],
                inflight=x["P"],
                frames=1 + x["rival"],
                pages=x["pages"],
                payload=(1 + x["rival"]) * x["depth"] * 24576,
                allocated=x["request"],
                regs=x["regs"],
                joint_ns=median(samples),
                p10_ns=np.percentile(samples, 10),
                p90_ns=np.percentile(samples, 90),
                chain_ns=x["local"]["median"],
            )
        )
    assert (
        len(rows)
        == len({(x["sm"], x["depth"], x["inflight"], x["frames"], x["pages"]) for x in rows})
        == 450
    )
    write(root, "joint", rows)
    for r in rows:
        if r["inflight"] == 1 and r["depth"] == 3 and r["sm"] in (1, device["sms"]):
            print(
                "K64",
                r["sm"],
                r["frames"],
                r["pages"],
                round(r["joint_ns"], 2),
                round(r["chain_ns"], 2),
            )


def boundaries(root):
    raw = read(root, "boundaries")
    times = []
    edges = []
    for x in raw:
        key = dict(commit=x["stamp"]["commit"], gpu=x["stamp"]["uuid"], w=x["w"], b=x["b"])
        if "padded" in x:
            assert x["equal"] and x["b"] <= x["choice"]["end"]
            edges.append(dict(**key, padded=x["padded"], error=x["error"], **x["choice"]))
        else:
            r = x["runs"][-1]
            failures = sum(not v[2] for v in x["errors"])
            times.append(
                dict(
                    **key,
                    internal=r["A"][1],
                    external=r["B"][1],
                    ratio=r["A"][1] / r["B"][1],
                    layers=len(x["errors"]),
                    changed=failures,
                    drift=r["drift"],
                    max_delta=max(v[3] for v in x["errors"]),
                    max_abs=max(max(v[:2]) for v in x["errors"]),
                )
            )
    assert len(times) == len({(x["w"], x["b"]) for x in times}) == 75
    write(root, "paths", times)
    write(root, "edges", edges)
    print(
        "paths",
        len(times),
        sum(x["layers"] for x in times),
        sum(x["changed"] for x in times),
        max(x["max_delta"] for x in times),
        max(x["max_abs"] for x in times),
        geometric_mean(x["ratio"] for x in times),
        sum(x["drift"] > 0.03 for x in times),
    )
    print("edges", len(edges), max(v["error"] for v in edges))


def decode_steps(root):
    rows = []
    for x in read(root, "decode_steps"):
        events = x["events"]
        assert all(e[3] for e in events)
        rows.append(
            dict(
                commit=x["stamp"]["commit"],
                gpu=x["stamp"]["uuid"],
                arm=x["arm"],
                sequence=x["request_batch"],
                b=x["b"],
                step=x["position"],
                paired=x["same_prefix"],
                nodes=len(events),
                jq=sum(e[0] == "jq_moe" for e in events),
                us=(max(e[2] for e in events) - min(e[1] for e in events)) / 1000,
            )
        )
    assert len(rows) == 40
    write(root, "decode_steps", rows)
    for arm in (0, 1):
        eligible = [r for r in rows if r["paired"] and r["arm"] == arm]
        print(
            "decode",
            arm,
            len(eligible),
            sorted({v["nodes"] for v in eligible}),
            [median(r["us"] for r in eligible if r["b"] == n) for n in (1, 2, 3)],
            median(r["us"] for r in eligible),
        )


def readiness(root):
    counts = read(root, "readiness")
    assert len(counts) == 1024
    steps = wins = bypass = 0
    for record in counts:
        n, width, target, limit = record["case"]
        assert n * target == len(record["order"]) and width in (8, 16, 32, 64, 128)
        needs = [{k % n for k in range(a, b)} for a, b in record["ranges"]]
        pending = list(range(16))
        progress = Counter()
        for block, code in zip([None, *record["order"]], record["values"], strict=True):
            if block is not None:
                progress[block] += 1
            finished = {i for i, count in progress.items() if count >= target}
            allowed = [i for i, s in enumerate(needs) if s <= finished]
            assert code & 65535 == sum(1 << i for i in allowed)
            first = next((k for k in pending[:limit] if k in allowed), -1)
            assert (code >> 16) - 1 == first
            if first >= 0:
                bypass += int(first != pending[0])
                wins += 1
                pending.remove(first)
            steps += 1
        assert len(finished) == n
    print("readiness", len(counts), steps, 16 * steps, wins, bypass)
