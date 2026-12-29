"""Explicit milestone coverage map. It records open work even in a partial archive."""

import gzip
import lzma
from pathlib import Path

from archive import strict
from evidence import require
from protocols import contracts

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
    "baseline": ("9369886", "history/preflight.json", "baseline/run.sh"),
    "slots": ("9369886", "history/slots.jsonl", "baseline/run.sh"),
    "plans": (
        "dcaf0d5",
        "segments-dcaf0d5/typed/records.json.xz",
        "verify.sh --views --segmented --results results/segments-dcaf0d5",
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
    "shared": ("dcaf0d5", "segments-dcaf0d5/shared/records.json.xz", "shared/run.sh"),
    "arms": (
        "5840d71",
        "mechanisms-5840d71/sha256.json",
        "verify.sh --paired mechanisms --results results/mechanisms-5840d71",
    ),
    "six": (
        "dcaf0d5",
        "smoke-dcaf0d5/sha256.json",
        "verify.sh --paired smoke --results results/smoke-dcaf0d5",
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
    from ack.pack import verify as ack
    from ack.repeat import read as wide
    from pairing.pack import verify as pairing
    from placement.pack import validate as edges
    from placement.pack import verify
    from protocols import fixed, workers
    from regressions import dispositions, join, priority
    from relations import verify_views
    from shared_check import shared
    from sources.pack import verify as sources
    from storage.pack import verify as storage

    folder = root / "layout-f429b6a"
    n, _, total, source = verify_views((root / SOURCES["plans"][1]).parent, segmented=True)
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
    _, _, _, rev = verify_views(folder / "typed", padded=True)
    require(rev.startswith(SOURCES["claims"][0]), "ledger protocol revision")
    workers(folder / "workers", rev)
    fixed(folder, rev)
    shared((root / SOURCES["shared"][1]).parent, source)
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
