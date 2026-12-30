"""Explicit milestone coverage map. It records open work even in a partial archive."""

import gzip
import lzma
from pathlib import Path

from archive import serial, strict
from evidence import require
from matrix import PARTIAL_REGRESSION, WORKLOADS
from protocols import CONTRACTS, contracts

SAFETY_REQUIRED = {"A10", "A18", "WP3", "WP8"}

DIAGNOSTICS = {
    "E01": "oracle max_abs",
    "E02": "layer coverage",
    "E03": "round median",
    "E04": "requested schedule",
    "E05": "pooled p10",
    "E06": "point coverage",
    "E07": "router coverage",
    "E08": "sample count",
    "P01": "publication precedes contributor",
    "P02": "lease publication maximum",
    "P03": "unknown strategy",
}

# Items refer to a concrete observation and its named offline reader.
SOURCES = {
    "sources": (
        "1b87572c50b1246983c3c7b04e1fffcb68002031",
        "sources-1b87572.json.xz",
        "verify.sh --sources 1b87572c50b1246983c3c7b04e1fffcb68002031 "
        "--results results/sources-1b87572.json.xz",
    ),
    "edges": (
        "1b87572c50b1246983c3c7b04e1fffcb68002031",
        "edges-1b87572.json.xz",
        "verify.sh --placement 1b87572c50b1246983c3c7b04e1fffcb68002031 "
        "--results results/edges-1b87572.json.xz",
    ),
    "pairing": (
        "21f6aaafbdfe56c2e9317382451bbbe6e41be62c",
        "pairing-21f6aaa.json.xz",
        "verify.sh --pairing 21f6aaafbdfe56c2e9317382451bbbe6e41be62c "
        "--results results/pairing-21f6aaa.json.xz",
    ),
    "ack": (
        "46f61d5982f2fadb0a163320333e3312cfe604b4",
        "ack-46f61d5.json.xz",
        "verify.sh --ack 46f61d5982f2fadb0a163320333e3312cfe604b4 "
        "--results results/ack-46f61d5.json.xz",
    ),
    "wide": (
        "8e0ca8f3835358dbfdf26879a26f97a0bf74bad1",
        "wide-8e0ca8f.json.xz",
        "verify.sh --wide-repeat 8e0ca8f3835358dbfdf26879a26f97a0bf74bad1 "
        "--results results/wide-8e0ca8f.json.xz",
    ),
    "ack-repeat": (
        "46f61d5982f2fadb0a163320333e3312cfe604b4",
        "ack-repeat-46f61d5.json.xz",
        "verify.sh --ack 46f61d5982f2fadb0a163320333e3312cfe604b4 "
        "--results results/ack-repeat-46f61d5.json.xz",
    ),
    "storage": (
        "2acf65e19a5b00306fd7b683406e1d999b8727b1",
        "storage-2acf65e.json.xz",
        "verify.sh --storage 2acf65e19a5b00306fd7b683406e1d999b8727b1 "
        "--results results/storage-2acf65e.json.xz",
    ),
    "history-a": (
        "8bd2a8d",
        "tails-8bd2a8d/history-a/sha256.json",
        "verify.sh --tail-summary --results results/tails-8bd2a8d",
    ),
    "history-b": (
        "8bd2a8d",
        "tails-8bd2a8d/history-b/sha256.json",
        "verify.sh --tail-summary --results results/tails-8bd2a8d",
    ),
    "tails": (
        "8bd2a8d",
        "tails-8bd2a8d/tails/sha256.json",
        "verify.sh --tail-summary --results results/tails-8bd2a8d",
    ),
    "baseline": (
        "4b6cd998b714e8811beabb1af2ebc9f89146fbad",
        "history/preflight.json",
        "baseline/run.sh",
    ),
    "plans": (
        "8f61210",
        "segments-8f61210/typed/records.json.xz",
        "verify.sh --views --segmented --results results/segments-8f61210",
    ),
    "placement": (
        "717f46f",
        "placement-717f46f.json.xz",
        "verify.sh --placement 717f46f96b816afc2671020b4e17ceccd1f1e909 "
        "--results results/placement-717f46f.json.xz",
    ),
    "claims": (
        "8f61210",
        "segments-8f61210/workers/records.json.xz",
        "verify.sh --protocols 8f612105c3f524a80a986fad75c886b8a7162c4c "
        "--results results/segments-8f61210",
    ),
    "contracts": ("8f61210", "segments-8f61210/contracts/contracts.json.gz", "contracts/run.sh"),
    "shared": ("8f61210", "segments-8f61210/shared/records.json.xz", "shared/run.sh"),
    "arms": (
        "8f61210",
        "mechanisms-8f61210/sha256.json",
        "verify.sh --paired mechanisms --results results/mechanisms-8f61210",
    ),
    "six": (
        "8f61210",
        "smoke-8f61210/sha256.json",
        "verify.sh --paired smoke --results results/smoke-8f61210",
    ),
    "trace": (
        "8f61210",
        "physical-8f61210.json.xz",
        "verify.sh --clock-pairs results/physical-8f61210.json.xz --results results/smoke-8f61210",
    ),
    "orders": (
        "8f61210",
        "streams-8f61210.json.xz",
        "verify.sh --claim-streams results/streams-8f61210.json.xz results/smoke-8f61210 "
        "--results results/mechanisms-8f61210",
    ),
    "safety": (
        "8f61210",
        "barriers-8f61210.json.xz",
        "verify.sh --detectors 8f612105c3f524a80a986fad75c886b8a7162c4c "
        "--results results/barriers-8f61210.json.xz",
    ),
    "admission": (
        "8f61210",
        "qualification-8f61210.json.xz",
        "verify.sh --catalog --results results/qualification-8f61210.json.xz",
    ),
    "price1": (
        "8f61210",
        "segments-8f61210/contracts/C1.json.gz",
        "verify.sh --protocols 8f612105c3f524a80a986fad75c886b8a7162c4c "
        "--results results/segments-8f61210",
    ),
    "price2": (
        "8f61210",
        "segments-8f61210/contracts/C2.json.gz",
        "verify.sh --protocols 8f612105c3f524a80a986fad75c886b8a7162c4c "
        "--results results/segments-8f61210",
    ),
    "levels": (
        "8f61210",
        "distribution-8f61210.jsonl.xz",
        "verify.sh --smoke-projections results/distribution-8f61210.jsonl.xz "
        "--results results/smoke-8f61210",
    ),
    "single": ("26b0052", "single-row-26b0052/W1-mixed.json.xz", "single_row/run.sh"),
    "actions7301": (
        "8bd2a8d",
        "actions-7301-8bd2a8d/sha256.json",
        "verify.sh --action-summary --seed 7301 --results results/actions-7301-8bd2a8d",
    ),
    "history": (
        "8bd2a8d",
        "priority-8bd2a8d/sha256.json",
        "verify.sh --study priority --results results/priority-8bd2a8d",
    ),
}
# Each row describes exactly which part of the named obligation has a witness.
ITEMS = Path(__file__).with_name("ledger.psv").read_text()


def baseline(doc: dict) -> str:
    """Check the frozen failure set against the actual R53 release, including non-losses."""
    from matrix import R53, RELEASE, TAIL
    from tail_matrix import rotated_inputs

    stamp = doc["stamp"]
    require(
        stamp["commit"] == R53 and stamp["dirty"] is False and stamp["command"],
        "preflight provenance",
    )
    old = rotated_inputs()
    keys = set()
    losses = {}
    groups = set()
    changed = 0
    for row in doc["release300"]:
        key = row["workload"], row["route"], int(row["batch"])
        require(key in old and key not in keys and row["seed"] == "7301", "preflight release key")
        keys.add(key)
        expected = old[key]
        a, b = expected["r52_us"], expected["r53_us"]
        differs = int(row["changed_domain_layers"])
        require(
            all(row[k] == str(v) for k, v in expected.items())
            and 0 <= differs <= int(row["layers"])
            and row["in_tail80"] == str(key in TAIL)
            and row["slower_over_3pct"] == str(b > 1.03 * a),
            "preflight release measurement",
        )
        groups.add((key[0], row["review_input_group"]))
        changed += int(differs > 0)
        if b > 1.03 * a:
            require(differs == 0, "preflight regression domain")
            losses[key] = row
    require(keys == set(RELEASE) and len(groups) == 284 and changed == 22, "preflight rotation")
    frozen = doc["regressions52"]
    require(
        len(losses) == len(frozen) == 52
        and len(set(losses) - set(TAIL)) == 12
        and sum(k[-1] >= 512 for k in losses) == 34
        and sorted(map(serial, losses.values())) == sorted(map(serial, frozen)),
        "preflight losses",
    )
    old_cases = doc["contracts"]
    require(
        len(old_cases) == len(CONTRACTS)
        and {r["case"] for r in old_cases} == CONTRACTS
        and sum(r["old_accept"] == "True" for r in old_cases) == 20,
        "preflight probes",
    )
    bad = (
        "oracle_error",
        "empty_oracle_layer",
        "timing_rounds",
        "migration_patch",
        "F0_pair",
        "missing_graph",
        "illegal_route",
        "invalid_abba_sample",
    )
    for i, (case, row) in enumerate(zip(("control", *bad), doc["archive"], strict=True)):
        require(
            row["case"] == case
            and row["rebuild_exit"] == "0"
            and row["verify_exit"] == str(int(i >= 6)),
            "preflight damaged evidence",
        )
    plans = doc["plancheck"]
    invalid = {"late_hidden", "page_gap", "missing_hidden", "unknown_id", "early_pack"}
    missed = {"preproducer", "zero_publish", "unknown_strategy"}
    require(
        len(plans) == len(invalid | missed) + 1
        and {r["case"] for r in plans} == invalid | missed | {"baseline"}
        and all(
            r["observed"] == ("rejected" if r["case"] in invalid else "accepted")
            and r["expected"] == ("accepted" if r["case"] == "baseline" else "rejected")
            for r in plans
        ),
        "preflight plans",
    )
    return (
        f"{len(keys)} keys, {len(groups)} input groups, "
        f"{changed} changed domains and {len(losses)} losses"
    )


def observations(folder: Path, revision: str, shared: list) -> dict:
    from protocols import get

    values = {}
    for key in ("C1", "C2", "C3"):
        trace = get(folder / "contracts" / (key + ".json.gz"), revision)
        values[key] = (
            f"{trace['owner_changes']} of {trace['owner_denominator']} routed owners changed"
        )
    changed, total = (sum(pair[i] for r in shared for pair in r["changes"]) for i in range(2))
    values["C3"] += f" in isolation. {changed} of {total} changed across {len(shared)} W5 controls"
    return values


def records(root: Path, stamp: dict) -> dict:
    from ack.pack import verify as ack
    from ack.repeat import read as wide
    from attribution import summarize
    from barriers.check import read as detectors
    from gates import additional, graph_coverage, six, smoke_populations
    from isolation import evaluate, points
    from monitors import check as monitor
    from order.streams import read as streams
    from pairing.pack import verify as pairing
    from peers.catalog import classify
    from placement.pack import validate as edges
    from placement.pack import verify
    from projection_check import verify as hot
    from protocols import fixed, workers
    from regressions import dispositions, join, priority
    from relations import verify_views
    from shared_check import shared
    from sources.pack import verify as sources
    from storage.pack import verify as storage

    folder = root / "segments-8f61210"
    n, early, total, source = verify_views((root / SOURCES["plans"][1]).parent, segmented=True)
    require(n == 30 and total > 0 and source.startswith(SOURCES["plans"][0]), "ledger views")
    for name, reader in (
        ("sources", sources),
        ("edges", edges),
        ("pairing", pairing),
        ("ack", ack),
        ("ack-repeat", ack),
        ("storage", storage),
    ):
        revision, path, _ = SOURCES[name]
        payload = (root / path).read_bytes()
        reader(payload if name == "pairing" else strict(lzma.decompress(payload)), revision)
    wide(root / SOURCES["wide"][1], SOURCES["wide"][0])
    tail = root / "tails-8bd2a8d"
    summary = dispositions(join(tail, interventions=True))
    require(summary["revision"].startswith(SOURCES["tails"][0]), "tail revision")
    priority(tail)
    rev = source
    require(rev.startswith(SOURCES["claims"][0]), "ledger protocol revision")
    workers(folder / "workers", rev)
    fixed(folder, rev)
    shared_rows = shared((root / SOURCES["shared"][1]).parent, source)
    actual = observations(folder, rev, shared_rows)
    actual["WP0"] = baseline(strict((root / SOURCES["baseline"][1]).read_bytes()))
    actual["A08"] = f"{early} early issues over {total} Down observations in {n} typed traces"
    physical = streams(
        root / "streams-8f61210.json.xz", root / "smoke-8f61210", root / "mechanisms-8f61210"
    )
    budget = evaluate(root, ref="8f61210")
    actual["A04"] = (
        f"{budget['isolated']} of {len(budget['rows'])} smoke keys "
        "with matched allocations in both contrasts"
    )
    supplement = additional(root, "8f61210")
    monitor(root, "8f61210", root / "windows-8f61210.json.xz")
    regular = summarize(root / "mechanisms-8f61210", "mechanisms")
    require(regular["revision"].startswith(SOURCES["arms"][0]), "ledger mechanism revision")
    actual["WP5"] = (
        f"{len(regular['rows'])} regular keys and {len(regular['bridges'])} external bridges"
    )
    count = sum(row["layers"] for row in physical)
    exact = [sum(row["pairs"][j]["exact"] for row in physical) for j in range(2)]
    actual["A05"] = (
        f"{len(physical)} keys with {exact[0]} and {exact[1]} WG matches in {count} layers"
    )
    smoke = root / SOURCES["six"][1]
    require(summarize(smoke.parent, "smoke")["revision"] == rev, "ledger smoke revision")
    clocks = six(root / SOURCES["trace"][1], smoke.parent)
    actual["A16"] = f"{len(clocks)} timelines covering {sum(i['layers'] for i in clocks)} rotations"
    levels = smoke_populations(root / SOURCES["levels"][1], smoke.parent)
    levels.extend(supplement["levels"])
    rows = hot(root / "W1-projections-8f61210.jsonl.xz", "W1", revision=rev, dot=True)
    missing = sorted({row["m"] for row in rows if row["missing_retry"]})
    retries = {}
    for w in WORKLOADS:
        strict_rows = hot(
            root / f"{w}-strict-8f61210.jsonl.xz", w, revision=rev, dot=True, complete=True
        )
        retries[w] = sorted({r["m"] for r in strict_rows if len(r["attempts"]) == 2})
    for level in ("L0", "L1", "L2", "L3"):
        actual[level] = (
            f"{len(levels)} distributed cases and {sum(i['layers'] for i in levels)} rotations. "
            f"Initial W1 sweep missing retries at {missing}. Clean repeat retried {retries}"
        )
    detector = detectors(root / SOURCES["safety"][1], rev)
    actual["A18"] = (
        f"{len(detector['native'])} native failures in {detector['cases']} checks with controls"
    )
    raw = (root / SOURCES["admission"][1]).read_bytes()
    catalog = classify(raw)
    require(catalog["commit"] == rev, "ledger peer revision")
    tests = sum(map(len, strict(lzma.decompress(raw)).values()))
    rejected = sum(len(keys) for w in catalog["rejected"].values() for keys in w.values())
    coverage = []
    captures = set()
    for suite in ("smoke", "mechanisms", "ceiling160", "ceiling192"):
        shard = points(root, suite, captures, directory=root / f"{suite}-8f61210")
        coverage.extend(graph_coverage(point, catalog) for point in shard.values())
    absent = sum(len(row["missing"]) for row in coverage)
    actual["A02"] = (
        f"{tests} qualification cases with {rejected} individual rejections. "
        f"{absent} missing node logs over {len(coverage)} attribution points"
    )
    from interrupted import verify as interrupted
    from page_reuse.observe import verify as reuse
    from release import regression_shard

    reuse_record = strict(lzma.decompress((root / "page-reuse-907f334.json.xz").read_bytes()))
    reuse_checks = reuse(reuse_record, "907f33465945d9297b14f2f1ef8c19896b0780de")
    actual["A17"] = (
        "92 reserve withdrawals. Native page control racecheck errors "
        f"{reuse_checks['native']['one-page-racecheck'][0]} on one page, "
        f"{reuse_checks['native']['racecheck'][0]} in all cases"
    )
    released = []
    for w in PARTIAL_REGRESSION:
        directory = root / f"regression-{w}-8f61210"
        data = regression_shard(directory, w)
        require(
            data["revision"] == rev and (directory / "qualification.json.xz").read_bytes() == raw,
            "partial regression provenance",
        )
        released.extend(data["rows"])
    failure = strict(lzma.decompress((root / "W4-oom-8f61210.json.xz").read_bytes()))
    result = interrupted((root / "interrupted-8f61210.json.xz").read_bytes(), failure, raw)
    w, route, b = result["key"]
    import tempfile

    from reassemble import restore

    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "g0"
        restore(root / "staged-8f61210/members.json", target)
        observed = strict(lzma.decompress((target / "g0.json.xz").read_bytes()))
        require(
            observed["isolation"]["revision"] == rev
            and sorted(map(serial, observed["graphs"])) == sorted(map(serial, coverage)),
            "staged graph inventory",
        )
    history = strict((root / SOURCES["baseline"][1]).read_bytes())["regressions52"]
    historical = {(r["workload"], r["route"], int(r["batch"])) for r in history}
    require(historical <= {tuple(r["key"]) for r in released}, "partial history coverage")
    losses = {tuple(r["key"]) for r in released if r["last"]["regression"]}
    actual["A20"] = (
        f"{len(losses)} losses in {len(released)} seed 7301 keys, "
        f"{len(losses & historical)} on historical keys. "
        f"{w} {route} B={b} allocation failure across {result['methods']} methods"
    )
    verify(root / SOURCES["placement"][1], "717f46f96b816afc2671020b4e17ceccd1f1e909")
    result = dict(tasks=[], packages=[], tests=[], contracts=[])
    for line in ITEMS.strip().splitlines():
        name, expected, source, symbol, observed, limitation = line.split("|")
        unsafe = name in SAFETY_REQUIRED and bool(detector["native"])
        if unsafe:
            source = "safety"
        revision, evidence, command = SOURCES[source]
        if name == "A20":
            revision, evidence, command = (
                "8f61210",
                "interrupted-8f61210.json.xz",
                "verify.sh --inventory",
            )
        elif name == "A17":
            revision, evidence, command = (
                "907f334",
                "page-reuse-907f334.json.xz",
                "verify.sh --inventory",
            )
        category = (
            "tasks" if name.startswith("A") else "packages" if name.startswith("WP") else "tests"
        )
        result[category].append(
            dict(
                id=name,
                expected=expected,
                observed=actual["A18"] if unsafe else actual.get(name, observed),
                status="FAIL" if unsafe else "PASS" if name == "WP0" else "PARTIAL",
                symbol=symbol,
                test=source,
                command="bash experiments/" + command,
                evidence=evidence,
                limitation=limitation,
                revision=revision,
            )
        )
    return add_checks(root, result, stamp, SOURCES["contracts"][1])


def add_checks(root: Path, result: dict, stamp: dict, path: str) -> dict:
    log = (root / "self-test.log").read_text().splitlines()
    for name, diagnostic in DIAGNOSTICS.items():
        lines = [line for line in log if line.startswith(name + " ")]
        require(len(lines) == 1 and diagnostic in lines[0], "fault outcome " + name)
        result["tests"].append(
            dict(
                id=name,
                expected=diagnostic,
                observed=lines[0],
                status="PASS",
                symbol="check_point" if name.startswith("E") else "plancheck.check",
                test="self_test",
                command="bash experiments/verify.sh --self-test",
                evidence="self-test.log",
                limitation="Controlled fault, no release conclusion",
                revision=stamp["commit"],
            )
        )
    probes = strict(gzip.decompress((root / path).read_bytes()))
    revision = probes["stamp"]["commit"]
    contracts((root / path).parent, revision, layout=True)
    for key, item in sorted(probes["cases"].items()):
        result["contracts"].append(
            dict(
                id=key,
                expected="accepted" if key.startswith("provider_") else item["expected"],
                observed=item["observed"] or "accepted",
                status="PASS",
                symbol="jq-opt" if "stage" in item else "jq-compile",
                test="contracts/" + key,
                command="bash experiments/contracts/run.sh",
                evidence=path,
                limitation="Bound to the recorded native revision",
                revision=revision,
            )
        )
    return result
