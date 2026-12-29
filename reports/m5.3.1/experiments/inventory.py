"""Evidence index. Coverage is necessary for a gate and never grants one."""

import gzip
import hashlib
import re
from pathlib import Path

from archive import serial, strict
from evidence import Reject, require
from ledger_rows import DIAGNOSTICS, ITEMS, baseline
from matrix import R53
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
    "bridge_inputs": "mechanisms-W1-8f61210/sha256.json",
    "extra_claims": "streams-W3-8f61210.json.xz",
    "extra_inputs": "mechanisms-W3-8f61210/sha256.json",
    "projection_levels": "extra-populations-8f61210.jsonl.xz",
    "clocks": "extra-physical-8f61210.json.xz",
    "row_sweep": "W1-projections-8f61210.jsonl.xz",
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


def release_links(doc: dict, revision: str, gate: str = "G1") -> None:
    """Require the same native records checked by the suite and protocol readers."""
    need = required(gate)
    require(doc["run"]["commit"] == revision, "ledger test revision")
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
        "admission": "regression/qualification.json.xz",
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
    rules = {}
    for line in ITEMS.strip().splitlines():
        key, expected, group, symbol, _, _ = line.split("|")
        rules[key] = (expected, symbol, studies[group])
    require(set(rules) == TASKS | PACKAGES | (TESTS - DIAGNOSTICS.keys()), "release rule coverage")
    for group in SETS:
        for row in doc[group]:
            name = row["id"]
            if name not in need:
                require(
                    row["status"] != "PASS" or row["revision"] == revision,
                    "unrelated extra pass " + name,
                )
                continue
            if group == "contracts":
                require(
                    row["evidence"] == contracts and row["revision"] == revision,
                    "ledger contract link " + name,
                )
            elif name in rules:
                expected, symbol, evidence = rules[name]
                require(
                    row["expected"] == expected
                    and row["symbol"] == symbol
                    and row["evidence"] == evidence
                    and (name == "WP0" or row["revision"] == revision),
                    "ledger release link " + name,
                )


def check(root: Path, *, revision: str | None = None) -> dict:
    doc = strict((root / "ledger.json").read_bytes())
    validate(doc, root, progress=revision is None)
    if revision is None:
        from ledger_rows import records

        compare_rows(doc, records(root, doc["run"]))
    else:
        release_links(doc, revision)
    return {k: len(doc[k]) for k in SETS}


def faults() -> None:
    from copy import deepcopy

    results = Path(__file__).resolve().parent.parent / "results"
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
    paths = {entry["evidence"] for items in rows.values() for entry in items}
    paths.update(COMPANIONS.values())
    catalog = {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths}
    doc = dict(run=stamp, sources=catalog, **rows)
    validate(doc, root, progress=True)
    return serial(doc)


def collect(source: Path, target: Path, log_path: Path | None = None) -> None:
    """Run faults on the clean installation and create a separate immutable index copy."""
    import shlex
    import shutil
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
    require(not target.exists(), "fresh ledger destination")
    require(
        source.resolve() == Path(__file__).resolve().parent.parent / "results",
        "installed evidence root",
    )
    require(
        target.is_absolute() and not target.resolve().is_relative_to(source.resolve()),
        "external ledger copy",
    )

    if log_path is None:
        require(not stamp["dirty"], "clean self-test checkout")
        log = subprocess.run(
            [sys.executable, "-O", str(Path(__file__).with_name("verify.py")), "--self-test"],
            check=True,
            capture_output=True,
            timeout=300,
        )
        raw = serial(stamp) + b"\n" + log.stdout
    else:
        # Re-indexing is a pure reduction. Preserve the original self-test
        # command and revision even when newer records have been added.
        raw = log_path.read_bytes()
        stamp = strict(raw.splitlines()[0])
        require(stamp["dirty"] is False, "dirty self-test log")
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("ledger.json", "self-test.log"))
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
