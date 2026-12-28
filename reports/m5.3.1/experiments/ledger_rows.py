"""Explicit milestone coverage map. It records open work even in a partial archive."""

import gzip
from pathlib import Path

from archive import strict
from evidence import require
from protocols import contracts

# Items refer to a concrete observation and its named offline reader.
SOURCES = {
    "baseline": ("9369886", "history/preflight.json", "baseline/run.sh"),
    "slots": ("9369886", "history/slots.jsonl", "baseline/run.sh"),
    "plans": ("1d1077e", "typed/records.json.xz", "verify.sh --views"),
    "claims": (
        "1d1077e",
        "workers/records.json.xz",
        "verify.sh --protocols 1d1077eb9c4ed97f7a20765c0f73b3498e361d90",
    ),
    "contracts": ("1d1077e", "contracts/contracts.json.gz", "contracts/run.sh"),
    "shared": ("1d1077e", "shared/records.json.xz", "shared/run.sh"),
    "arms": (
        "5840d71",
        "mechanisms-5840d71/sha256.json",
        "verify.sh --paired mechanisms --results results/mechanisms-5840d71",
    ),
    "six": (
        "5840d71",
        "smoke-5840d71/sha256.json",
        "verify.sh --paired smoke --results results/smoke-5840d71",
    ),
    "trace": ("5840d71", "clocks-5840d71.json.xz", "timeline/run.sh"),
    "levels": (
        "91908a8",
        "projections-91908a8/W1.jsonl.xz",
        "verify.sh --projections W1 --results results/projections-91908a8/W1.jsonl.xz",
    ),
    "single": ("26b0052", "single-row-26b0052/W1-mixed.json.xz", "single_row/run.sh"),
    "rotation": ("5840d71", "rotation-5840d71.json.xz", "rotation/run.sh"),
    "retry": ("d6f8beb", "retries-d6f8beb/a.json.xz", "retries/run.sh"),
    "actions": (
        "8bd2a8d",
        "actions-919-8bd2a8d/sha256.json",
        "verify.sh --study actions --seed 919 --results results/actions-919-8bd2a8d",
    ),
    "history": (
        "8bd2a8d",
        "priority-8bd2a8d/sha256.json",
        "verify.sh --study priority --results results/priority-8bd2a8d",
    ),
}
# Each row describes exactly which part of the named obligation has a witness.
ITEMS = Path(__file__).with_name("ledger.psv").read_text()


def records(root: Path, stamp: dict) -> dict:
    result = dict(tasks=[], packages=[], tests=[], contracts=[])
    for line in ITEMS.strip().splitlines():
        name, expected, source, symbol, observed, limitation = line.split("|")
        revision, evidence, command = SOURCES[source]
        category = (
            "tasks" if name.startswith("A") else "packages" if name.startswith("WP") else "tests"
        )
        result[category].append(
            dict(
                id=name,
                expected=expected,
                observed=observed,
                status="PASS" if name == "WP0" else "PARTIAL",
                symbol=symbol,
                test=source,
                command="bash experiments/" + command,
                evidence=evidence,
                limitation=limitation,
                revision=revision,
            )
        )
    faults = {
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
    log = (root / "self-test.log").read_text().splitlines()
    for name, diagnostic in faults.items():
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
    path = "contracts/contracts.json.gz"
    probes = strict(gzip.decompress((root / path).read_bytes()))
    revision = probes["stamp"]["commit"]
    contracts(root / "contracts", revision)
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
