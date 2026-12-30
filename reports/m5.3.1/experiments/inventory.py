"""Evidence index. Coverage is necessary for a gate and never grants one."""

import gzip
import hashlib
import re
from pathlib import Path

from archive import serial, strict
from evidence import Reject, require
from ledger_rows import DIAGNOSTICS, ITEMS, SAFETY_REQUIRED, baseline
from matrix import PARTIAL_REGRESSION, R53, WORKLOADS
from protocols import CONTRACTS

TASKS = {"A33", *(f"A{i:02}" for i in range(1, 21))}
PACKAGES = {f"WP{i}" for i in range(9)}
TESTS = {
    *(f"E{i:02}" for i in range(1, 9)),
    *(f"P{i:02}" for i in range(1, 4)),
    *(f"D{i}" for i in range(1, 5)),
    *(f"C{i}" for i in range(1, 4)),
    *(f"L{i}" for i in range(6)),
    *(f"X{i}" for i in range(1, 6)),
}
SETS = dict(tasks=TASKS, packages=PACKAGES, tests=TESTS, contracts=CONTRACTS)
FIELDS = {
    "expected",
    "observed",
    "status",
    "symbol",
    "test",
    "command",
    "evidence",
    "limitation",
    "revision",
}
STATUS = {"PASS", "FAIL", "PARTIAL", "BLOCKED", "REJECTED_OPTION"}


def index(rows: list, keys: set, name: str) -> dict:
    require(type(rows) is list and len(rows) == len(keys), name + " count")
    table = {row["id"]: row for row in rows}
    require(set(table) == set(keys), name + " identity")
    return table


# Companion captures used when the first parent alone cannot identify a contrast.
COMPANIONS = {
    **{f"{w}_inputs": f"regression-{w}-8f61210/sha256.json" for w in PARTIAL_REGRESSION},
    "staged_g0": "staged-8f61210/members.json",
    "regression_prefix": "interrupted-8f61210.json.xz",
    "regression_failure": "W4-oom-8f61210.json.xz",
    "first_repeat": "tails-8bd2a8d/history-a/sha256.json",
    "interventions": "tails-8bd2a8d/tails/sha256.json",
    "priority": "priority-8bd2a8d/sha256.json",
    "low_cap": "ceiling160-8f61210/sha256.json",
    "high_cap": "ceiling192-8f61210/sha256.json",
    "projection_levels": "extra-populations-8f61210.jsonl.xz",
    "clocks": "extra-physical-8f61210.json.xz",
    "row_sweep": "W1-projections-8f61210.jsonl.xz",
    **{f"strict_{w}": f"{w}-strict-8f61210.jsonl.xz" for w in WORKLOADS},
    "windows": "windows-8f61210.json.xz",
    "fixed": "segments-8f61210/fixed/records.json.xz",
    "shared_price": "segments-8f61210/contracts/C3.json.gz",
}


def validate(doc: dict, root: Path, *, progress: bool = False) -> None:
    require(set(doc) == set(SETS) | {"sources", "run"}, "ledger schema")
    require(
        doc["run"]["dirty"] is False
        and re.fullmatch("[a-f0-9]{40}", doc["run"]["commit"])
        and doc["run"]["command"],
        "ledger provenance",
    )
    sources = set(COMPANIONS.values()) if progress else set()
    tables = {}
    for category, names in SETS.items():
        rows = index(doc[category], names, category)
        tables[category] = rows
        for name, row in rows.items():
            require(
                row.keys() == FIELDS | {"id"}
                and all(type(row[k]) is str and row[k].strip() for k in FIELDS),
                "ledger fields " + name,
            )
            require(
                row["status"] in STATUS - {"REJECTED_OPTION"}
                and re.fullmatch("[0-9a-f]{7,40}", row["revision"]),
                "mandatory obligation " + name,
            )
            sources.add(row["evidence"])
    require(sources == doc["sources"].keys(), "ledger source inventory")
    for path, digest in doc["sources"].items():
        source = root / path
        require(
            source.is_file()
            and not source.is_symlink()
            and source.resolve().is_relative_to(root.resolve())
            and hashlib.sha256(source.read_bytes()).hexdigest() == digest,
            "ledger evidence " + path,
        )
        if source.name == "sha256.json":
            entries = strict(source.read_bytes())
            require(entries and "summary.csv" in entries, "ledger study inventory")
            for member, value in entries.items():
                file = source.parent / member
                require(
                    file.is_file()
                    and not file.is_symlink()
                    and file.name == member
                    and hashlib.sha256(file.read_bytes()).hexdigest() == value,
                    "ledger study member " + member,
                )
    origin = tables["packages"]["WP0"]
    require(
        origin["evidence"] == "history/preflight.json"
        and origin["revision"] == R53
        and origin["observed"] == baseline(strict((root / origin["evidence"]).read_bytes())),
        "ledger historical input",
    )
    contracts = {item["evidence"] for item in tables["contracts"].values()}
    require(len(contracts) == 1, "mixed probe evidence")
    record = strict(gzip.decompress((root / contracts.pop()).read_bytes()))
    require(set(record["cases"]) == CONTRACTS, "ledger probe set")
    for name, case in record["cases"].items():
        entry = tables["contracts"][name]
        expected = "accepted" if name.startswith("provider_") else case["expected"]
        actual = case["observed"] or "accepted"
        require(
            entry["expected"] == expected
            and entry["observed"] == actual
            and entry["revision"] == record["stamp"]["commit"]
            and (entry["status"] == "PASS")
            == (expected in actual and case.get("exit", 1) == int(expected != "accepted")),
            "ledger probe mismatch " + name,
        )
    log = (root / "self-test.log").read_text().splitlines()
    require(
        log
        and strict(log[0].encode()) == doc["run"]
        and log[-1] == "Evidence self-test passed. No milestone gate was requested.",
        "ledger self-test boundary",
    )
    for name in sorted(TESTS):
        if not name.startswith(("E", "P")):
            continue
        item = tables["tests"][name]
        matches = [line for line in log if line.startswith(name + " ")]
        require(
            len(matches) == 1
            and item["observed"] == matches[0]
            and item["expected"] == DIAGNOSTICS[name]
            and DIAGNOSTICS[name] in matches[0]
            and item["revision"] == doc["run"]["commit"]
            and item["status"] == "PASS"
            and item["evidence"] == "self-test.log",
            "ledger fault diagnostic " + name,
        )


def compare_rows(doc: dict, expected: dict) -> None:
    """Compare every reported field, including descriptions and incomplete results."""
    for group, keys in SETS.items():
        actual = index(doc[group], keys, group)
        derived = index(expected[group], keys, group)
        for key in sorted(keys):
            require(actual[key] == derived[key], "ledger reconstruction " + key)


def required(gate: str) -> set:
    require(gate in ("G0", "G1"), "unknown inventory gate")
    if gate == "G1":
        return set().union(*SETS.values())
    return (
        {f"WP{i}" for i in range(6)}
        | {f"A{i:02}" for i in range(1, 11)}
        | {"A33", "A12"}
        | {name for name in TESTS if not name.startswith("X")}
        | set(CONTRACTS)
    )


def study_files() -> dict:
    contracts = "contracts/contracts.json.gz"
    workers = "workers/records.json.xz"
    typed = "typed/records.json.xz"
    price = "shared/records.json.xz"
    studies = {
        "plans": typed,
        "claims": workers,
        "contracts": contracts,
        "shared": price,
        "price1": "contracts/C1.json.gz",
        "price2": "contracts/C2.json.gz",
        "arms": "mechanisms/sha256.json",
        "six": "smoke/sha256.json",
        "orders": "g0.json.xz",
        "trace": "g0.json.xz",
        "levels": "distribution.jsonl.xz",
        "safety": "detectors.json.xz",
        "admission": "qualification.json.xz",
        "baseline": "history/preflight.json",
        "edges": "withdrawals/edges.json.xz",
        "wide": "withdrawals/wide.json.xz",
        "storage": "withdrawals/storage.json.xz",
        "single": "withdrawals/W1-mixed.json.xz",
        "pairing": "withdrawals/pairing.json.xz",
        "placement": "withdrawals/placement.json.xz",
        "ack": "withdrawals/ack.json.xz",
        "sources": "withdrawals/sources.json.xz",
    }
    for name in ("history", "history-a", "history-b", "tails", "actions7301"):
        studies[name] = "regressions.json.xz"
    return studies


def native_rows(root: Path, revision: str, gate: str, stamp: dict) -> dict:
    """Index the packet after the protocol and suite readers have checked the inputs."""
    import lzma

    from barriers.check import read as detectors
    from clock_index import CASES
    from ledger_rows import add_checks, observations
    from matrix import ATTRIBUTION, BRIDGES, MECHANISMS, SUITES, WORKLOADS
    from relations import verify_views
    from shared_check import shared

    def packed(name):
        return strict(lzma.decompress((root / name).read_bytes()))

    files = study_files()
    need = required(gate)
    safety = detectors(root / files["safety"], revision)
    n, early, down, sha = verify_views(root / "typed", segmented=True)
    require(sha == revision and n and down, "ledger typed revision")
    pricing = shared(root / "shared", revision)
    prices = observations(root, revision, pricing)
    protocols = strict(gzip.decompress((root / files["contracts"]).read_bytes()))
    g0 = packed("g0.json.xz")
    mechanisms = packed("mechanisms.json.xz")
    require(
        mechanisms["revision"] == g0["isolation"]["revision"] == revision, "ledger study revision"
    )
    graphs = g0["graphs"]
    require(
        [tuple(row["key"]) for row in mechanisms["rows"]] == list(MECHANISMS)
        and [tuple(row["key"]) for row in mechanisms["bridges"]] == list(BRIDGES)
        and [tuple(row["key"]) for row in g0["physical"]]
        == [key for w in WORKLOADS for key in SUITES["mechanisms"] if key[0] == w]
        and [(row["suite"], tuple(row["key"])) for row in graphs]
        == [(name, key) for name in ATTRIBUTION for key in SUITES[name]],
        "ledger attribution coverage",
    )
    missing = sum(len(row["missing"]) for row in graphs)
    physical = g0["physical"]
    clocks = [r for r in physical if tuple(r["key"]) in CASES]
    drift = sum(any(r["drift"].values()) for r in clocks)
    require(len(clocks) == len(CASES), "ledger timeline population")
    budgets = g0["isolation"]
    clean = budgets["isolated"] == len(budgets["rows"]) > 0
    peers = packed(files["admission"])
    levels = g0["populations"]
    results = {
        "plans": f"{n} typed traces with {early} early issues among {down} routed Down leases",
        "claims": f"{len(protocols['defaults'])} defaults with worker and fixed-owner traces",
        "contracts": f"{len(protocols['cases'])} probes, {len(protocols['storage'])} layout checks",
        "shared": prices["C3"],
        "price1": prices["C1"],
        "price2": prices["C2"],
        "arms": f"{len(mechanisms['rows'])} regular keys and {len(mechanisms['bridges'])} bridges",
        "six": f"{budgets['isolated']} of {len(budgets['rows'])} clean resource matches",
        "orders": f"{len(physical)} orders over {sum(r['layers'] for r in physical)} layers",
        "trace": f"{len(clocks)} timelines with {drift} drifting keys",
        "levels": f"{len(levels)} cases covering {sum(r['layers'] for r in levels)} rotations",
        "admission": f"{sum(map(len, peers.values()))} qualification cases, "
        f"{sum(r['calls'] for r in graphs)} observed calls, {missing} missing node logs",
        "baseline": baseline(strict((root / files["baseline"]).read_bytes())),
        "safety": f"{len(safety['native'])} native failures in {safety['cases']} checks",
    }
    incomplete = set()
    unsafe = set()
    if safety["native"]:
        unsafe.update(SAFETY_REQUIRED)
    if missing:
        incomplete.update(("A01", "A02", "A33", "WP1", "L4", "L5", "WP5", "WP8"))
    if drift:
        incomplete.update(("A05", "A16", "WP5"))
    if not clean:
        incomplete.update(("A04", "WP5", "L4"))
    if not all(r.get("launches", 0) > 0 for r in levels):
        incomplete.update(("A11", "L0", "L1", "WP5"))
    if not early:
        incomplete.update(("A08", "D1", "WP2"))
    if gate == "G1":
        data = packed("regressions.json.xz")
        details = data["outcomes"]["details"]
        repeated = [r for r in details if r["historical"] and r["native_status"] == "reproduced"]
        residuals = [
            r
            for name in ("regression", "holdout")
            for r in data[name]["checked"]
            if r["status"]["status"] == "reproduced"
        ]
        # Repeating an effect or a transfer does not establish its cause.
        if repeated or residuals:
            incomplete.update(("A20", "WP7", "WP8"))
        for group, path in files.items():
            if path == "regressions.json.xz":
                results[group] = (
                    f"{len(details)} historical and tail keys, {len(repeated)} "
                    f"repeated historic losses and {len(residuals)} repeated incremental losses"
                )
        counts = strict((root / "withdrawals.json").read_bytes())["counts"]
        for group, path in files.items():
            if path.startswith("withdrawals/"):
                results[group] = (
                    f"{counts[Path(path).name.removesuffix('.json.xz')]} records in {path}"
                )
    rows = dict(tasks=[], packages=[], tests=[], contracts=[])
    for line in ITEMS.strip().splitlines():
        key, expected, group, symbol, _, _ = line.split("|")
        category = next(k for k, keys in SETS.items() if key in keys)
        pending = key not in need
        status = (
            "BLOCKED"
            if pending
            else "FAIL"
            if key in unsafe
            else "PARTIAL"
            if key in incomplete
            else "PASS"
        )
        rows[category].append(
            dict(
                id=key,
                expected=expected,
                symbol=symbol,
                test=group,
                evidence="g0.json.xz" if pending else files[group],
                revision=R53 if key == "WP0" else revision,
                command=f"bash experiments/verify.sh --gate {gate} --results results",
                observed="Outside the attribution packet" if pending else results[group],
                limitation="Requires release evidence"
                if pending
                else "Native synchronization failures"
                if key in unsafe
                else "Unresolved observations in this packet"
                if key in incomplete
                else f"{gate} evidence coverage only. No automatic performance promotion",
                status=status,
            )
        )
    return add_checks(root, rows, stamp, files["contracts"])


def check(root: Path, *, revision: str | None = None, gate: str = "G1") -> dict:
    doc = strict((root / "ledger.json").read_bytes())
    validate(doc, root, progress=revision is None)
    if revision is None:
        from ledger_rows import records

        compare_rows(doc, records(root, doc["run"]))
    else:
        # G0 is also readable in a complete packet. Its required subset
        # stays fixed even when additional release observations exist.
        scope = "G1" if (root / "freeze.json").exists() else gate
        compare_rows(doc, native_rows(root, revision, scope, doc["run"]))
    return {k: len(doc[k]) for k in SETS}


def faults() -> None:
    from copy import deepcopy

    results = Path(__file__).resolve().parent.parent / "results"
    from gates import graph_faults

    graph_faults(results)
    before = strict((results / "history/preflight.json").read_bytes())
    baseline(before)
    before["regressions52"][0] = before["regressions52"][1]
    try:
        baseline(before)
    except Reject as exc:
        require(str(exc) == "preflight losses", "preflight loss diagnostic")
    else:
        raise Reject("accepted repeated historical loss")
    doc = strict((results / "ledger.json").read_bytes())
    compare_rows(doc, doc)
    for group, name, field, value in (
        ("tasks", "A08", "status", "PASS"),
        ("tests", "C2", "observed", "No measurements"),
        ("tests", "D1", "evidence", "self-test.log"),
        ("packages", "WP8", "revision", "a" * 40),
    ):
        changed = deepcopy(doc)
        row = next(r for r in changed[group] if r["id"] == name)
        require(row[field] != value, "unchanged ledger mutation")
        row[field] = value
        try:
            compare_rows(changed, doc)
        except Reject as exc:
            require(str(exc) == "ledger reconstruction " + name, "ledger row diagnostic")
        else:
            raise Reject("accepted changed ledger " + name)
    for key, names in SETS.items():
        rows = [dict(id=i) for i in sorted(names)]
        index(rows, names, key)
        for subset in (
            [],
            rows[:-1],
            rows[:-1] + [rows[0]],
            rows + [rows[-1]],
            rows[:-1] + [dict(id="extra")],
        ):
            try:
                index(subset, names, key)
            except Reject as exc:
                require(str(exc) in (key + " count", key + " identity"), "ledger diagnostic")
            else:
                raise Reject("accepted broken " + key)


def generate(root: Path, stamp: dict) -> bytes:
    from ledger_rows import records

    rows = records(root, stamp)
    return document(root, stamp, rows, progress=True)


def document(root: Path, stamp: dict, rows: dict, *, progress: bool = False) -> bytes:
    paths = {entry["evidence"] for items in rows.values() for entry in items}
    if progress:
        paths.update(COMPANIONS.values())
    catalog = {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths}
    doc = dict(run=stamp, sources=catalog, **rows)
    validate(doc, root, progress=progress)
    return serial(doc)


def fault_log() -> bytes:
    """Keep the reader identity distinct from the native binaries it checks."""
    import shlex
    import subprocess
    import sys
    from datetime import datetime, timezone

    repo = Path(__file__).resolve().parents[3]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    stamp = dict(
        command=shlex.join(sys.orig_argv),
        commit=git("rev-parse", "HEAD"),
        dirty=bool(git("status", "--porcelain")),
        time=datetime.now(timezone.utc).isoformat(),
        interpreter=sys.executable,
    )
    require(not stamp["dirty"], "clean self-test checkout")
    log = subprocess.run(
        [sys.executable, "-O", str(Path(__file__).with_name("verify.py")), "--self-test"],
        check=True,
        capture_output=True,
        timeout=300,
    )
    return serial(stamp) + b"\n" + log.stdout


def collect(source: Path, target: Path, log_path: Path | None = None) -> None:
    """Run faults on the clean installation and create a separate immutable index copy."""
    import shutil

    require(not target.exists(), "fresh ledger destination")
    require(
        source.resolve() == Path(__file__).resolve().parent.parent / "results",
        "installed evidence root",
    )
    require(
        target.is_absolute() and not target.resolve().is_relative_to(source.resolve()),
        "external ledger copy",
    )

    raw = fault_log() if log_path is None else log_path.read_bytes()
    stamp = strict(raw.splitlines()[0])
    require(stamp["dirty"] is False, "dirty self-test log")

    # Nested packets carry their own immutable reader log and task ledger.
    def top_level(path, names):
        return {"ledger.json", "self-test.log"} if Path(path) == source else set()

    shutil.copytree(source, target, ignore=top_level)
    (target / "self-test.log").write_bytes(raw)
    (target / "ledger.json").write_bytes(generate(target, stamp))
    print(check(target))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reindex", type=Path, metavar="CLEAN_LOG")
    options = parser.parse_args()
    collect(options.results, options.out, options.reindex)
