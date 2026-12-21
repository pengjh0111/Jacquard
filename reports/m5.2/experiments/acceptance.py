"""Join final release comparisons and test evidence without requiring a GPU."""

import csv
import gzip
import json
from collections import Counter
from statistics import geometric_mean, median

from .analysis import read as trials
from .analysis import write


def summarize(root):
    with (root / "release.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (root / "revisions.csv").open() as f:
        paired = {(x["w"], x["route"], x["b"]): x for x in csv.DictReader(f)}
    assert len(rows) == len(paired) == 300
    revision = rows[0]["commit"]
    assert revision.startswith("8e0a91c")
    for r in rows:
        old = paired.pop((r["w"], r["route"], r["b"]))
        assert old["commit"] == revision == r["commit"]
        assert r["layers"] == old["layers"] and r["oracle_gpu"] == old["gpu"]
        r.update(
            pair_gpu=old["gpu"],
            pair_old_us=old["old_us"],
            pair_new_us=old["new_us"],
            pair_speedup=old["ratio"],
            pair_drift=old["drift"],
        )
    assert not paired
    write(root, "release", rows)

    # Count missing, unadmitted, eager and untuned cases separately.
    methods = {}
    clocks = []
    with gzip.open(root / "release.jsonl.gz", "rt") as f:
        for d in map(json.loads, f):
            for r in d["rows"]:
                last = r["attempts"][-1]
                assert 1 <= len(r["attempts"]) <= 2
                assert len(r["attempts"]) == 1 or r["attempts"][0]["drift"]
                clocks.extend(v for a in r["attempts"] for arm in a["clocks"] for v in arm)
                for m, meta in d["stamp"]["versions"].items():
                    record = methods.setdefault(
                        m,
                        dict(
                            commit=revision,
                            gpu=d["stamp"]["uuid"],
                            method=m,
                            version=meta["version"],
                            eligible=0,
                            rejected=0,
                            error=0,
                            eager=0,
                            untuned=0,
                            best=0,
                        ),
                    )
                    result = last["results"].get(m)
                    if result is None:
                        assert (
                            any("error" in x for x in d["admission"][m])
                            or "error" in r["checks"][m]
                        )
                        kind = "rejected"
                    elif "error" in result:
                        kind = "error"
                    elif not result["graph"]:
                        kind = "eager"
                    elif result["source"] == "untuned":
                        kind = "untuned"
                    else:
                        kind = "eligible"
                    record[kind] += 1
    wins = Counter(r["best"] for r in rows)
    assert sum(wins.values()) == 300 and set(wins) <= set(methods)
    for method, stats in methods.items():
        stats["best"] = wins[method]
        print("external", method, stats)
    write(root, "admission", list(methods.values()))
    for key in ("temperature.gpu", "clocks.sm", "clocks.mem"):
        vals = [float(c[key]) for c in clocks]
        print(key, min(vals), max(vals))

    def read(name):
        path = root / name
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
            data = json.load(f)
        stamp = data.get("stamp", data)
        assert not stamp["dirty"] and stamp["command"] and stamp["commit"]
        return data

    with gzip.open(root / "audit.jsonl.gz", "rt") as f:
        audit = list(map(json.loads, f))
    assert {x["label"] for x in audit} == {"L0", "mixed", "pair32"}
    assert all(
        x["stamp"]["commit"] == revision
        and not x["stamp"]["dirty"]
        and x["sass_equal"]
        and x["generated"]
        and x["dump"]
        and "invalid initial phase" in x["rejected"]
        for x in audit
    )
    gate = (root.parent / "check.log").read_text()
    assert gate.startswith(revision) and "0 tests failed out of 36" in gate
    assert "376 passed, 1 skipped" in gate and "All checks passed!" in gate
    assert revision in (root / "source-audit.txt").read_text()
    assert read("caps.json.gz")["results"] and read("steps.json.gz")["rows"]
    assert len(read("contracts.json")["results"]) == 11
    assert read("trtllm.json")["factory"].endswith("create_moe")
    for label in ("sglang.json", "sglang6.json"):
        assert read(label)["backend"] == "jacquard"
    assert len(read("serve.json")["results"]) > 0
    reject = read("reject.json")
    assert "no exact match" in str(reject["missing"]) and "bfloat16" in str(reject["dtype"])
    events = read("vllm6.json")["runs"]["run1"]
    ratios = [float(r["ratio"]) for r in rows]
    stable = [float(r["ratio"]) for r in rows if not r["drift"]]
    errors = [float(r["error"]) for r in rows]
    absolute = sorted(map(abs, errors))
    frozen = trials(root, "routing")
    assert len(frozen) == len({(x["w"], x["route"], x["b"]) for x in frozen}) == 300
    assert all(x["previous"].startswith("76c16aa") for x in frozen)
    layers = [r for x in frozen for r in x["layers"]]
    natural = [r for r in layers if "valid" in r]
    assert len(layers) == 608 and len(natural) == 152
    assert all(not any(r["changed_bytes"]) for r in layers)
    assert all(r["valid"] == x["b"] for x in frozen if x["route"] == "natural" for r in x["layers"])
    result = dict(
        commit=revision,
        frozen_bytes_changed=sum(sum(v["changed_bytes"]) for v in layers),
        router_changes=sum(
            (v["old"]["form"], v["old"]["splits"]) != (v["new"]["form"], v["new"]["splits"])
            for v in natural
        ),
        valid_tokens=sum(v["valid"] for v in natural),
        choices=sum(v["choices"] for v in natural),
        ids_changed=sum(v["changed"] for v in natural),
        max_weight_delta=max(v["weight_delta"] for v in natural),
        max_output_delta=max(v["output_delta"] for v in natural),
        gpu=rows[0]["gpu"],
        keys=len(rows),
        layers=sum(int(r["layers"]) for r in rows),
        max_abs=max(float(r["max_abs"]) for r in rows),
        geomean=geometric_mean(ratios),
        minimum=min(ratios),
        maximum=max(ratios),
        wins=sum(x >= 1 for x in ratios),
        above=sum(x > 1.03 for x in ratios),
        band=sum(abs(x - 1) <= 0.03 for x in ratios),
        below=sum(x < 0.97 for x in ratios),
        retries=sum(int(r["attempts"]) > 1 for r in rows),
        stable=len(stable),
        stable_geomean=geometric_mean(stable),
        paired_gpu=rows[0]["pair_gpu"],
        paired_geomean=geometric_mean(float(r["pair_speedup"]) for r in rows),
        paired_wins=sum(float(r["pair_speedup"]) >= 1 for r in rows),
        prediction_low=sum(e < 0 for e in errors),
        prediction_signed=median(errors),
        prediction_abs=median(absolute),
        p90_abs=absolute[269],
        max_rel=absolute[-1],
        stream_ratio=geometric_mean(float(r["streaming_us"]) / float(r["jq_us"]) for r in rows),
        best_below_stream=sum(float(r["best_us"]) < float(r["streaming_us"]) for r in rows),
        sass_equal=len(audit),
        vllm_gpu=read("vllm6.json")["uuid"],
        vllm_hits=sum(x["kernel_counts"]["jq_moe"] for x in events),
        vllm_nodes=sum(
            bool(t[3]) for x in events for t in x["expert_events_ns"] if t[0] == "jq_moe"
        ),
    )
    write(root, "acceptance", [result])
    print("acceptance", result)
