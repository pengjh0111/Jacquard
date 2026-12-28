"""Evidence index. Coverage is necessary for a gate and never grants one."""

import gzip
import hashlib
import re
from pathlib import Path

from archive import serial, strict
from evidence import Reject, require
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


def validate(doc: dict, root: Path) -> None:
    require(set(doc) == set(SETS) | {"sources", "run"}, "ledger schema")
    require(
        doc["run"]["dirty"] is False
        and re.fullmatch("[a-f0-9]{40}", doc["run"]["commit"])
        and doc["run"]["command"],
        "ledger provenance",
    )
    sources = set()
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
            and item["expected"] in matches[0]
            and item["status"] == "PASS"
            and item["evidence"] == "self-test.log",
            "ledger fault diagnostic " + name,
        )


def check(root: Path) -> dict:
    doc = strict((root / "ledger.json").read_bytes())
    validate(doc, root)
    return {k: len(doc[k]) for k in SETS}


def faults() -> None:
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
    catalog = {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths}
    doc = dict(run=stamp, sources=catalog, **rows)
    validate(doc, root)
    return serial(doc)


def collect(source: Path, target: Path) -> None:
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
    require(not stamp["dirty"] and not target.exists(), "clean source and fresh ledger destination")
    require(
        source.resolve() == Path(__file__).resolve().parent.parent / "results",
        "installed evidence root",
    )
    require(
        target.is_absolute() and not target.resolve().is_relative_to(source.resolve()),
        "external ledger copy",
    )

    log = subprocess.run(
        [sys.executable, "-O", str(Path(__file__).with_name("verify.py")), "--self-test"],
        check=True,
        capture_output=True,
        timeout=300,
    )
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("ledger.json", "self-test.log"))
    (target / "self-test.log").write_bytes(serial(stamp) + b"\n" + log.stdout)
    (target / "ledger.json").write_bytes(generate(target, stamp))
    print(check(target))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    collect(options.results, options.out)
