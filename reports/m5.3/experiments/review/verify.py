"""Read the pinned M5.2/M5.3 records independently. No CUDA or local captures needed."""

import csv
import gzip
import json
import lzma
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean as gm
from statistics import median

import numpy as np

result = Path("reports/m5.3/results")
audit = Path(sys.argv[1]) if len(sys.argv) > 1 else result / "review"


def data(name, base=result):
    with gzip.open(base / (name + ".jsonl.gz"), "rt") as f:
        return list(map(json.loads, f))


def key(row):
    return row["w"], row["r"], row["b"]


def history():
    def read(name):
        with lzma.open(Path("reports/m5.2/results") / (name + ".jsonl.xz")) as f:
            yield from map(json.loads, f)

    execution = {}
    for d in read("final_replay"):
        w, b, r, *_ = d["inputs"]
        ids = {}
        for phase, cta, leases in d["inputs"][10]:
            for lid, spans in leases:
                assert lid not in ids
                ids[lid] = (phase, cta, len(spans))
        execution[w, b, r] = ids
    counts = Counter()
    for d in read("logical"):
        k = d["w"], d["b"], d["route"]
        if k not in execution:
            continue
        actual = execution.pop(k)
        assert len(actual) == len(d["leases"])
        tiles = defaultdict(list)
        for i, row in enumerate(d["leases"]):
            owner, p, e, start, stop = row[:5]
            phase, cta, n = actual[i]
            assert p == phase and stop - start == n
            if row[9] < 2:
                continue
            for u in range(start, stop):
                tiles[p, e, u].append((owner, cta, row[8]))
        for v in tiles.values():
            assert sorted(x[2] for x in v) == [0, 1]
            counts["total"] += 1
            counts["same_executor"] += len({x[1] for x in v}) == 1
            counts["same_owner"] += len({x[0] for x in v}) == 1
        counts["keys"] += 1
    assert not execution and counts["total"] == 26470 and counts["same_executor"] == 22621
    print("A13 archived split tiles", dict(counts))


def release():
    table = list(csv.DictReader((result / "release.csv").open()))
    items = {(r["w"], r["route"], int(r["b"])): r for r in table}
    assert len(items) == len(table) == 300
    assert set(items) == {
        (w, r, b)
        for w in ["W1", "W2", "W3", "W4", "W5"]
        for r in ["natural", "uniform", "hot:8", "zipf:1.2"]
        for b in (1, 2, 3, 4, 8, 16, 24, 32, 64, 128, 200, 256, 512, 700, 1024)
    }
    tuned = {}
    for impl in ["vllm", "sglang"]:
        for w, (e, n) in enumerate(
            [(128, 768), (128, 1536), (64, 1024), (8, 14336), (64, 1408)], 1
        ):
            p = Path("bench/compare/configs") / impl / f"E={e},N={n},device_name=NVIDIA_H800.json"
            tuned[f"W{w}", impl + "-triton"] = json.loads(p.read_text())
    records = {}
    config_checks = 0
    for d in data("release"):
        w = d["workload"]
        stamp = d["stamp"]
        assert not stamp["dirty"] and not stamp["original"]["dirty"]
        passed = {m for m, tests in d["admission"].items() if all("error" not in a for a in tests)}
        for m in passed:
            assert [(x["tokens"], x["dist"]) for x in d["admission"][m]] == [
                (8, "uniform"),
                (64, "uniform"),
            ]
        for row in d["rows"]:
            b, r = row["b"], row["dist"]
            k = w, r, b
            assert k not in records
            published = items[k]
            assert int(published["layers"]) == row["layers"]
            assert stamp["commit"] == published["commit"]
            assert stamp["original"]["commit"] == published["original"]
            assert int(published["attempts"]) == len(row["attempts"])
            assert stamp["uuid"] == published["uuid"] and d["seed"] == 7301
            assert (d["mode"] == "full") == (r == "natural")
            applicable = passed - {m for m, test in row["checks"].items() if "error" in test}
            for t in row["attempts"]:
                timings = t["results"]
                assert set(timings) == applicable
                for m, v in timings.items():
                    assert v["graph"] and v["source"] != "untuned"
                    if r == "natural":
                        assert row["checks"][m]["legal"] >= 0.999 * b
                    if (w, m) in tuned:
                        assert v["source"] == "tuned" and v["config"] == tuned[w, m][str(b)]
                        config_checks += 1
                assert set(t["drift"]) == {
                    m for m, v in timings.items() if abs(v["rounds"][1] / v["rounds"][0] - 1) > 0.03
                }
            assert len(row["attempts"]) == 1 + bool(row["attempts"][0]["drift"])
            final = row["attempts"][-1]
            winner = min((v["median"], m) for m, v in timings.items() if not m.startswith("jq-"))[1]
            assert winner == published["peer"]
            assert published["source"] == timings[winner]["source"]
            assert published["drift"].split() == final["drift"]
            assert all(timings[m]["source"] == "default" for m in ["jq-original", "jq-default"])
            for name, method in [
                ("new", "jq-default"),
                ("old", "jq-original"),
                ("peer", winner),
            ]:
                for p in ("p10", "median", "p90"):
                    assert float(published[name + "_" + p]) == timings[method][p]

            def ratios(trial):
                t = trial["results"]
                new = t["jq-default"]["median"]
                return (
                    t["jq-original"]["median"] / new,
                    min(v["median"] for m, v in t.items() if not m.startswith("jq-")) / new,
                    t["sglang-triton"]["median"] / new,
                )

            assert ratios(final)[:2] == (
                float(published["old_over_new"]),
                float(published["ratio"]),
            )
            records[k] = dict(
                first=ratios(row["attempts"][0]),
                last=ratios(final),
                drift=final["drift"],
                w=winner,
                config=timings[winner].get("config"),
            )
    assert set(records) == set(items)
    print("attempts", sum(len(row["attempts"]) for d in data("release") for row in d["rows"]))
    for band, select in [
        ("B1-4", lambda k: k[2] < 8),
        ("B8", lambda k: k[2] == 8),
        ("B16-256", lambda k: 16 <= k[2] <= 256),
        ("B512-1024", lambda k: k[2] >= 512),
        ("internal", lambda k: k[1] == "natural"),
        ("external", lambda k: k[1] != "natural"),
    ]:
        sub = {k: v["last"][0] for k, v in records.items() if select(k)}
        worst = min(sub, key=sub.get)
        print(
            band,
            len(sub),
            "old/new",
            round(gm(sub.values()), 6),
            "new slower >3%",
            sum(1 / v > 1.03 for v in sub.values()),
            "worst",
            worst,
            round(1 / sub[worst], 6),
        )
    print(
        "release",
        len(records),
        "config comparisons",
        config_checks,
        "layers",
        sum(int(r["layers"]) for r in table),
        "winners",
        dict(Counter(x["w"] for x in records.values())),
    )
    for label, iteration, select in [
        ("all", "last", lambda k, x: True),
        ("first attempts", "first", lambda k, x: True),
        ("stable", "last", lambda k, x: not x["drift"]),
        (
            "JQ and top peer stable",
            "last",
            lambda k, x: not set(x["drift"]) & {"jq-default", "jq-original", x["w"]},
        ),
        ("large", "last", lambda k, x: k[2] >= 512),
        (
            "large stable trio",
            "last",
            lambda k, x: k[2] >= 512
            and not set(x["drift"]) & {"jq-default", "jq-original", x["w"]},
        ),
        ("exclude W4 hot duplicate", "last", lambda k, x: k[:2] != ("W4", "hot:8")),
        ("one per W4 duplicate", "last", lambda k, x: k[:2] != ("W4", "uniform")),
    ]:
        values = [x[iteration] for k, x in records.items() if select(k, x)]
        print(
            label,
            len(values),
            "old/new, peer/new, tuned SGLang/new",
            *[round(gm(a), 6) for a in zip(*values, strict=True)],
            "peer wins",
            sum(x[1] < 1 for x in values),
        )
    return records, items


def mechanisms():
    peer = {key(x): x for x in data("peer")}
    arms = [r for r in data("arms") if r["r"] != "frozen"]
    assert len(arms) == len(peer) == 71
    assert len({key(r) for r in arms}) == 71
    for r in arms:
        p = peer[key(r)]
        assert r["layers"] == p["layers"] and r["stamp"]["uuid"] == p["stamp"]["uuid"]
        assert r["stamp"]["seed"] == p["stamp"]["seed"] == 919

    def matched(row, a, b):
        return row["kernels"][a] == row["kernels"][b]

    for name, select in [
        ("all", lambda x: True),
        ("all matched", lambda x: matched(x, 0, 1) and matched(x, 1, 2)),
        ("F1,F2 matched", lambda x: matched(x, 1, 2)),
    ]:
        subset = [r for r in arms if select(r)]
        print(
            name,
            len(subset),
            "F1/F0,F2/F1",
            *[
                round(gm(row[k][-1]["B"][1] / row[k][-1]["A"][1] for row in subset), 6)
                for k in ["f0_f1", "f1_f2"]
            ],
        )
    pairs = []
    for row in arms:
        v = peer[key(row)]["attempts"][-1]["results"]["sglang-triton"]
        if v["source"] == "tuned":
            pairs.append(row["f0_f1"][-1]["A"][1] / v["median"])
    print("G0 tuned", len(pairs), "F0/peer", gm(pairs))
    for name in ["variants", "shape", "slice", "regression", "tail", "grid"]:
        rows = data(name)
        print(name, len(rows), "drift", sum(r["abba"][-1]["drift"] > 0.03 for r in rows))
        if name in ("regression", "tail"):
            for label in ("direct", "rotate", "migrate", "all"):
                subset = [
                    r
                    for r in rows
                    if r["label"] == label
                    and r["b"] >= 512
                    and r["stamp"]["seed"] == (7301 if name == "tail" else 919)
                ]
                print(
                    name,
                    label,
                    len(subset),
                    "A/B",
                    round(
                        gm(r["abba"][-1]["A"][1] / r["abba"][-1]["B"][1] for r in subset),
                        6,
                    ),
                    "unequal resources",
                    sum(
                        r["kernels"][0]["resources"] != r["kernels"][1]["resources"] for r in subset
                    ),
                )
        if name == "shape":
            for label in ("split", "nosplit"):
                x = [r for r in rows if r["label"] == label]
                print(
                    label,
                    len(x),
                    "unchanged lease keys",
                    sum(v["equal_work"] for v in x),
                )
    counts = Counter()
    for x in data("oracle-final"):
        s = x["schedule"]
        t = s["runtime"]["tables"]
        (entry,) = t["strategy"]
        assert entry["token_rows"] == 128 and entry["kind"] == "packed"
        i = next(
            i
            for i, v in enumerate(s["compile"]["variants"])
            if v["family"] == "token" and v["N"] == 128
        )
        counts[t["feed"][i]] += len(x["rows"])
        if x["w"] == "W5":
            j = next(
                j
                for j, v in enumerate(s["compile"]["variants"])
                if v == dict(family="row", N=32, S=1)
            )
            for index, label in [(i, "charged"), (j, "row32")]:
                up = t["up_source_cost" if index == i else "page_cost"][2 * index]
                down = t["page_cost"][2 * index + 1]
                print(
                    "W5",
                    x["mode"],
                    label,
                    [
                        price * pages + t["chain_fixed"][p] + t["merge_cost"][p]
                        for p, price, pages in [
                            (2 * index, up, 32),
                            (2 * index + 1, down, 44),
                        ]
                    ],
                )
    print("compiled routed TokenM feed by point", dict(counts))


def retest(items, final):
    rows = data("retest", audit)
    assert len(rows) == len({(r["seed"], key(r)) for r in rows}) == 15
    assert Counter(r["seed"] for r in rows) == {7301: 9, 15913: 6}
    for row in rows:
        stamp = row["stamp"]
        assert stamp["commit"] == items[key(row)]["commit"]
        assert stamp["uuid"] == items[key(row)]["uuid"]
        assert stamp["original"]["commit"] == items[key(row)]["original"]
        assert stamp["sglang"] == "0.5.5" and stamp["command"]
        assert all(
            "error" not in test
            for t in [*row["checks"].values(), row["admission"]]
            for test in t.values()
        )
        if row["seed"] == 7301:
            assert row["files"][f"{row['b']}_{row['r']}.pt"] == final[key(row)]["input_hash"]
        samples = row["samples"]
        assert not row["stamp"]["dirty"] and not row["stamp"]["original"]["dirty"]
        names = list(row["stamp"]["schedules"])
        assert len(samples) == 2 * len(names) * len(row["attempts"])
        for idx, test in enumerate(row["attempts"]):
            size = 2 * len(names)
            block = samples[idx * size : (idx + 1) * size]
            assert test["results"]["sglang-triton"]["source"] == "tuned"
            for method in names:
                if method.startswith("jq-"):
                    expected = "manual" if stamp["schedules"][method] else "default"
                    assert test["results"][method]["source"] == expected
            assert set(test["drift"]) == {
                m
                for m, v in test["results"].items()
                if abs(v["rounds"][1] / v["rounds"][0] - 1) > 0.03
            }
            assert [m for m, _ in block] == names + names[::-1]
            for name in names:
                a, b = [v for m, v in block if m == name]
                v = test["results"][name]
                assert v["graph"] and len(a) == len(b) == 50
                assert v["rounds"] == [median(a), median(b)]
                assert np.array_equal(
                    np.percentile(a + b, [10, 50, 90]),
                    [v["p10"], v["median"], v["p90"]],
                )
        assert not test["drift"]
        print(
            "retest",
            row["seed"],
            *key(row),
            *[round(test["results"][m]["median"], 3) for m in names],
        )
    print(
        "largest relative change vs published JQ medians",
        max(
            abs(x["attempts"][-1]["results"][m]["median"] / float(items[key(x)][col]) - 1)
            for x in rows
            if x["seed"] == 7301
            for m, col in [("jq-default", "new_median"), ("jq-original", "old_median")]
        ),
    )


def inputs(items):
    with gzip.open(audit / "inputs.json.gz") as f:
        d = json.load(f)
    assert d["stamp"]["command"] and not d["stamp"]["dirty"]
    expected = set()
    tail = set()
    duplicates = 0
    for (w, r, b), row in items.items():
        path = f"{w}/7301/{b}_{r}.pt"
        assert row["commit"] == d["stamp"]["commit"]
        files = {path, *(f"{w}/7301/layer{i}.pt" for i in range(int(row["layers"])))}
        expected.update(files)
        if b >= 256:
            tail.update(files)
        if w == "W4" and r == "uniform":
            assert d["hashes"][path] == d["hashes"][path.replace("uniform", "hot:8")]
            duplicates += 1
    assert expected == set(d["hashes"]) and tail == set(d["verified_tail"])
    print(
        "inputs and weights",
        len(expected),
        "verified against tail cache",
        len(tail),
        "W4 duplicates",
        duplicates,
    )


def contracts():
    doc = json.loads((audit / "contracts.json").read_text())
    assert doc["commit"].startswith("20b3dfd") and doc["command"] and not doc["dirty"]
    assert len(set(map(tuple, doc["matching_defaults"]))) == 10
    c = doc["cases"]
    assert not c["missing_prime"]["accepted"] and c["update_missing_prime"]["table_deltas"] == []
    assert doc["prime_keys"]["64_3_2_128_1_1_0_1_0_1"] is None
    assert (
        c["provider_runtime"]["table_deltas"] == c["provider_compile"]["table_deltas"] == ["feed"]
    )
    assert c["wrong_weight_layout"]["manifest_groups"] == [8, 4]
    assert all(
        not c[x]["accepted"]
        for x in [
            "drop_hidden",
            "bad_barrier",
            "bad_phase",
            "wrong_bands",
            "missing_chain_opcode",
            "update_old",
        ]
    )
    print(
        "native defaults",
        len(doc["matching_defaults"]),
        "contract probes",
        len(c),
        "rejected",
        sum(not x["accepted"] for x in c.values()),
    )
    print("identical after IR edits", [k for k, x in c.items() if x.get("changed") == []])
    updates = data("update", audit)
    assert len(updates) == 2
    for r, case in zip(updates, ["update_missing_prime", "provider_runtime"], strict=True):
        assert (
            r["stamp"]["command"]
            and not r["stamp"]["dirty"]
            and r["stamp"]["commit"] == doc["commit"]
        )
        assert r["update"] == c[case]["patch"]["runtime"]
        assert r["table_deltas"] == c[case]["table_deltas"] and r["changed_indices"]
        assert r["packed"][0] == r["packed"][1]
        print("public update", r["w"], r["table_deltas"], r["packed"], r["changed_indices"])
    print("manifest only", [k for k, x in c.items() if x.get("changed") == ["manifest.json"]])


def graphs(records, items):
    def read(*tags):
        rows = [r for tag in tags for r in data(tag, audit)]
        entries = {key(r): r for r in rows}
        assert len(rows) == len(entries) == len(items) and set(entries) == set(items)
        for k, r in entries.items():
            x = r["stamp"]
            expected = items[k]
            assert x["command"] and not x["dirty"] and x["seed"] == 7301
            assert x["commit"] == expected["original" if tags[0].endswith("base") else "commit"]
            assert x["uuid"] == expected["uuid"] and r["layers"] == int(expected["layers"])
        return entries

    base = read("graph-base")
    final = read("graph-final")
    peer = read("graph-vllm", "graph-sglang")
    before = read("cuts-base")
    after = read("cuts-final")
    cases = Counter()
    maximum = Counter()
    worst = Counter()
    changed = Counter()
    for k, r in final.items():
        p = peer[k]
        assert p["peer"] == r["peer"] == records[k]["w"]
        assert p["meta"]["source"] == items[k]["source"]
        assert p["meta"].get("config") == records[k]["config"]
        assert after[k]["hashes"] == r["hashes"] and before[k]["hashes"] == base[k]["hashes"]
        assert r["layers"] == len(r["checks"])
        for d, a, b in zip(r["checks"], before[k]["domains"], after[k]["domains"], strict=True):
            for method in ["old", "new", "peer"]:
                v = d[method]
                assert v["error"] is None and v["legal"] == k[2]
                worst[method] = max(worst[method], v["max_abs"])
            assert d["routes_equal"] and a["equal_to_old_graph"]
            assert b["equal_to_old_graph"] == d["bits_equal"]
            same = a["domain"] == b["domain"]
            if not same:
                changed[(k[0], a["units"] != b["units"])] += 1
            cases[(same, d["bits_equal"])] += 1
            maximum[(same, a["max_parts"], b["max_parts"])] += 1
            if same:
                assert d["bits_equal"]
    print(
        "graph (same unit domain, bit equal)",
        dict(cases),
        "max parts",
        dict(maximum),
        "max abs",
        dict(worst),
    )
    assert sum(cases.values()) == 608
    print("different graph domains by (workload, changed unit count)", dict(changed))
    return final


def shared(items):
    rows = data("shared", audit)
    assert len(rows) == len({key(r) for r in rows}) == 24
    ratios = {}
    for row in rows:
        stamp = row["stamp"]
        assert (
            stamp["command"] and stamp["commit"] == items[key(row)]["commit"] and not stamp["dirty"]
        )
        assert stamp["seed"] == 7301
        assert row["shared"] == [[[32184, 29451]], [[43829, 31032]]]
        for attempt in row["attempts"]:
            runs = attempt["runs"]
            assert len(runs) == 4 and all(len(x) == 50 for x in runs)
            assert (
                max(abs(median(runs[3 - j]) / median(runs[j]) - 1) for j in range(2))
                == attempt["drift"]
            )
        assert attempt["drift"] <= 0.03
        ratios[key(row)] = median(runs[0] + runs[3]) / median(runs[1] + runs[2])
    print("W5 counts", sum(r["owner_changes"] for r in rows), sum(r["leases"] for r in rows))
    print(
        "W5 routed/row32",
        gm(ratios.values()),
        "min",
        min(ratios.items(), key=lambda r: r[1]),
        "max",
        max(ratios.items(), key=lambda r: r[1]),
    )


history()
records, items = release()
mechanisms()
inputs(items)
contracts()
final = graphs(records, items)
retest(items, final)
shared(items)
