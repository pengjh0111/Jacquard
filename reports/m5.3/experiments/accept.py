"""Offline cross-check of the archived evidence. No installed GPU runtime required."""

import gzip
import json
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results"
commit = (root.parent / "check.log").read_text().splitlines()[0]
assert commit == "20b3dfd7905f2ccedc4afd38d9ecb53889ddd622"
expected = {
    (f"W{i}", r, b)
    for i in range(1, 6)
    for r in ("natural", "uniform", "zipf:1.2", "hot:8")
    for b in (1, 2, 3, 4, 8, 16, 24, 32, 64, 128, 200, 256, 512, 700, 1024)
}


def read(name):
    doc = json.loads((root / (name + ".json")).read_text())
    stamp = doc.get("stamp", doc)
    assert stamp["command"] and stamp["commit"] and not stamp["dirty"], name
    return doc


def load(name, count):
    with gzip.open(root / (name + ".jsonl.gz"), "rt") as f:
        data = list(map(json.loads, f))
    assert len(data) == count, (name, len(data), count)
    assert all(
        x["stamp"]["command"] and x["stamp"]["commit"] and not x["stamp"]["dirty"] for x in data
    ), name
    return data


for key in ("base", "main", "final"):
    data = load("oracle-" + key, 10)
    points = [(d["w"], r["route"], r["b"]) for d in data for r in d["rows"]]
    assert len(points) == len(expected) and set(points) == expected
    errors = [e for d in data for r in d["rows"] for e in r["errors"]]
    print(key, "points", len(points), "layers", len(errors), "worst absolute", max(errors))
    if key == "final":
        for entry in data:
            assert entry["stamp"]["commit"] == commit
            s = entry["schedule"]
            assert s["schema"] == 7 and s["compile"]["dispatch"] == "direct"
            assert s["compile"]["controllers"] == 1
            assert not any(s["runtime"]["ablation"][k] for k in ["migrate", "borrow"])
            k = entry["kernel"]
            assert all(
                k["resources"][n] == 0
                for n in ["stack_bytes", "spill_store_bytes", "spill_load_bytes"]
            )
            print(
                entry["w"],
                entry["mode"],
                k["threads"],
                k["resources"]["registers"],
                k["smem_bytes"],
                entry["workspace"],
            )
before = read("heddle-base")
after = read("heddle-main")
assert before["entries"] == after["entries"] and len(after["entries"]) == 10
assert all(k.startswith("warp.") for k in after["registry_keys"])
coverage = read("coverage")
assert len(coverage["rows"]) == 300
counts = coverage["total"]
assert counts == {k: sum(r[k] for r in coverage["rows"]) for k in counts}
print(
    "hidden", counts["shrink"], counts["leases"], 1 - counts["pred_after"] / counts["pred_before"]
)
for name in ("W1", "W5"):
    supply = read(name + "-mutation")
    assert "missing hidden producer" in supply["negative"]
    work = supply["execution"]
    assert work["self"]["feeds"] == 0 and work["delegate"]["feeds"] == work["self"]["chains"]
    access = read(name + "-access")["observations"]
    assert all(x["output_equal"] and x["domain_equal"] and x["ids_equal"] for x in access.values())
    assert not access["indirect"]["pack"] and access["whole"]["keys"] < access["sliced"]["keys"]
    print(
        name,
        "publications",
        access["whole"]["keys"],
        access["sliced"]["keys"],
        "pack",
        len(access["sliced"]["pack"]),
        "delegated",
        work["delegate"]["feeds"],
    )

for kind, n in {
    "pressure": 24,
    "few": 180,
    "panels": 12,
    "grid": 80,
    "storage": 110,
    "shape": 140,
    "rejected": 2,
    "early": 55,
    "variants": 405,
    "slice": 110,
    "cooperation": 24,
    "dot": 16,
    "opening": 45,
    "memcheck": 48,
}.items():
    load(kind, n)
eq = load("equality", 300)
execution = load("executed", 300)
for name, rows, field in [("lease", eq, "domain_match"), ("unit", execution, "cuts_equal")]:
    assert {(r["w"], r["r"], r["b"]) for r in rows} == expected
    assert all(r["bits_equal"] or not r[field] for r in rows)
    print(name, Counter((r[field], r["bits_equal"]) for r in rows))
assert all(r["routing_equal"] for r in eq)
print("actual execution", sum(r["leases"] for r in execution), sum(r["units"] for r in execution))
audit = read("hotspots")
assert len(audit["entries"]) == 10 and not audit["matches"]["obsolete"]
service = read("vllm")
events = [
    event
    for r in service["runs"]["run1"]
    for event in r["expert_events_ns"]
    if event[0] == "jq_moe"
]
assert len(events) == 48 and all(
    "jq_moe" not in r["kernel_counts"] for r in service["runs"]["run0"]
)
print("service", len(events), "graph", sum(bool(e[3]) for e in events))
for enabled in [0, 1]:
    doc = read(f"prefix-{enabled}")
    assert doc["rows"][1][2]["tokens"][:3] == [125, 9, 0]
    print("same prefix", enabled, doc["rows"][1][2]["top"][3], doc["prefill_top"][2])
assert (root / "sanitizer.log").read_text().count("ERROR SUMMARY: 0 errors") == 4
assert "ERROR SUMMARY: 0 errors" in (root / "layer-memcheck.txt").read_text()
assert all(p.stat().st_size < 5000000 for p in root.iterdir())
assert sum(p.stat().st_size for p in root.iterdir()) < 20000000

for name, n in [
    ("arms", 97),
    ("baseline", 71),
    ("peer", 71),
    ("units", 59),
    ("segments", 55),
    ("split", 15),
    ("regression", 525),
    ("handoff", 42),
]:
    rows = load(name, n)
    if name in {"units", "segments", "split", "regression", "handoff"}:
        assert all(x["stamp"]["commit"] == commit for x in rows)
    if name == "regression":
        assert len({(x["stamp"]["seed"], x["w"], x["r"], x["b"], x["label"]) for x in rows}) == n
        assert all(r["equal_work"] and r["first"]["leases"] == r["second"]["leases"] for r in rows)
        assert Counter(r["stamp"]["seed"] for r in rows) == {919: 420, 7301: 105}
    if name == "units":
        assert all(x["detail"]["advanced"] <= x["detail"]["multi"] for x in rows)
    if name == "segments":
        assert all(x["equal_work"] for x in rows)
    if name == "handoff":
        for row in rows:
            assert row["max_records"] <= 65536
            assert row["uncovered_ns"] == sum(row["masks_ns"].values())
            assert row["blocked_frames"] <= row["failures"]
            assert all(sample[13:] == sorted(sample[13:]) for sample in row["sample"])
            assert row["stamp_ns"]["drain"] <= row["stamp_ns"]["exit"]
        assert len({(x["policy"], x["w"], x["b"]) for x in rows}) == n
    if name == "split":
        for row in rows:
            a, b = row["probes"]
            assert a["tiles"] == b["tiles"] == b["distinct_groups"]
            assert all(
                p["concurrent"] <= p["distinct_groups"] and p["max_records"] <= 65536
                for p in [a, b]
            )

hot = load("hot", 71)
assert all(r["layers"] == 1 and r["peer"][-1]["results"]["sglang-triton"]["graph"] for r in hot)
nodes = read("nodes")
assert len(nodes["rows"]) == 10
for record in nodes["rows"]:
    assert not record.get("MEMCPY") and not record.get("MEMSET")
    assert len(record["nodes_ns"]) == 10 and all(
        x[0] == "jq_moe" and x[3] for x in record["nodes_ns"]
    )
print("node count", sum(len(r["nodes_ns"]) for r in nodes["rows"]))

tail = load("tail", 320)
assert len({(x["w"], x["r"], x["b"], x["label"]) for x in tail}) == 320
assert all(
    x["equal_work"] and x["stamp"]["commit"] == commit and x["stamp"]["seed"] == 7301 for x in tail
)

debug = read("watchdog")
for t in debug["tests"]:
    assert [v["epoch"] for v in t["rows"]] == list(range(2, 66))
    for v in t["rows"]:
        sample = v["sample"]
        assert sample[0] % 2 == 0 and sample[1] == v["epoch"] and sample[31] == 1
        assert sample[4] == sample[5] and sample[6] == sample[7] == sample[8]
        assert v["valid"] or v["issued"] == 0
    print("watchdog", t["w"], len(t["rows"]), sum(v["issued"] for v in t["rows"]))

menu = read("pages")["menu"]
assert len(menu) == 19 and len([x for x in menu if "reason" in x]) == 10
assert all(r["equal_cuts"] for r in load("pages", 16))
load("nativeK", 16)

released = read("release-env")
assert released["stamp"]["commit"] == commit
for x in load("release", 10):
    assert x["stamp"]["uuid"] == released["stamp"]["uuid"]
    assert x["stamp"]["commit"] == commit and x["seed"] == 7301
    assert set(x["admission"]) == set(released["selected"]) | {"jq-original"}
print("release environment", released["stamp"]["uuid"])
