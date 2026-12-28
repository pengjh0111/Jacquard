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
    "plans": (
        "f429b6a",
        "layout-f429b6a/typed/records.json.xz",
        "verify.sh --views --padded --results results/layout-f429b6a",
    ),
    "placement": (
        "717f46f",
        "placement-717f46f.json.xz",
        "verify.sh --placement 717f46f96b816afc2671020b4e17ceccd1f1e909 "
        "--results results/placement-717f46f.json.xz",
    ),
    "claims": (
        "f429b6a",
        "layout-f429b6a/workers/records.json.xz",
        "verify.sh --protocols f429b6a2fdb9bbfffd3b52ac09c8b94ce39ec8da "
        "--results results/layout-f429b6a",
    ),
    "contracts": ("f429b6a", "layout-f429b6a/contracts/contracts.json.gz", "contracts/run.sh"),
    "shared": ("f429b6a", "layout-f429b6a/shared/records.json.xz", "shared/run.sh"),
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


def records(root: Path, stamp: dict) -> dict:
    from placement.pack import verify
    from protocols import fixed, workers
    from relations import verify_views
    from shared_check import shared

    folder = root / "layout-f429b6a"
    n, _, total, rev = verify_views(folder / "typed", padded=True)
    require(n == 24 and total > 0 and rev.startswith(SOURCES["plans"][0]), "ledger views")
    workers(folder / "workers", rev)
    fixed(folder, rev)
    shared(folder / "shared", rev)
    verify(root / SOURCES["placement"][1], "717f46f96b816afc2671020b4e17ceccd1f1e909")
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
    path = SOURCES["contracts"][1]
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
