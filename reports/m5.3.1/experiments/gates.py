"""Rebuild matched contrasts and check that each physical record belongs to its timed run."""

import lzma
from pathlib import Path

import attribution
import clock_index
import diagnostics
import driver_stamp
import event_codec
import isolation
import projection_check
from archive import serial, strict, write_once
from archive import shard as source_shard
from causality import compare
from distribution import check as distribution
from evidence import require
from matrix import SMOKE, SUITES, WORKLOADS
from order import check as order


def parent(root: Path, key: tuple) -> dict:
    suite = "smoke" if key in SMOKE else "mechanisms"
    index = SUITES[suite].index(key)
    file = source_shard(root / suite, key[0]) / f"point-{index:04d}.json"
    return strict(file.read_bytes())


def physical(lab: Path, key: tuple) -> dict:
    if key in clock_index.CASES:
        index = clock_index.CASES.index(key)
        folder = lab / f"clocks-{index}"
        doc = clock_index.extract(lab, index)
    else:
        folder = lab / "order" / key[0] / str(SUITES["mechanisms"].index(key))
        arms = compare(folder)
        require(
            arms == strict((folder / "reduction.json").read_bytes()), "stale physical reduction"
        )
        logs = [strict((folder / m / "observation.json").read_bytes()) for m in clock_index.METHODS]
        doc = dict(arms=arms, logs=logs)
    return doc | dict(streams=order.observe(folder, doc))


def check_physical(doc: dict, key: tuple, point: dict) -> dict:
    require(tuple(point["key"]) == key, "physical parent key")
    arms = clock_index.check(doc, key, point["commit"])
    if key not in clock_index.CASES:
        driver_stamp.check(arms[0]["stamp"])
    for log, arm in zip(doc["logs"], arms, strict=True):
        isolation.join_clock(log, arm, point)
    from statistics import median

    drift = {}
    for log in doc["logs"]:
        times = [median(run["samples_us"]) for run in log["timing"]]
        drift[log["method"]] = [i for i in range(3) if abs(times[-1 - i] / times[i] - 1) > 0.03]
    return dict(key=key, drift=drift, **order.compare(doc, doc["streams"]))


def pack_populations(lab: Path, path: Path, cases: tuple) -> None:
    rows = []
    for key in cases:
        j = distribution.CASES.index(key)
        raw = lzma.decompress((lab / f"dist-{j}" / "observations.json.xz").read_bytes())
        distribution.verify(strict(raw), parent(lab, key), key)
        rows.append(raw + b"\n")
    write_once(path, event_codec.pack(b"".join(rows)))


def populations(path: Path, points: dict, cases: tuple) -> list:
    with lzma.open(path, "rb") as source:
        rows = list(source)
    require(len(rows) == len(cases) > 0, "projection population count")
    return [
        distribution.verify(event_codec.decode(line), points[key], key)
        for key, line in zip(cases, rows, strict=True)
    ]


def smoke_populations(path: Path, smoke: Path, *, lab: Path | None = None) -> list:
    points = isolation.points(smoke.parent, "smoke", set(), directory=smoke)
    cases = tuple(k for k in distribution.CASES if k in SMOKE)
    if lab is not None:
        pack_populations(lab, path, cases)
    return populations(path, points, cases)


def additional(root: Path, ref: str, *, lab: Path | None = None) -> dict:
    """The two populations outside smoke need separate mechanism parents."""
    captures = set()
    smoke = root / f"smoke-{ref}"
    selected = isolation.points(root, "smoke", captures, directory=smoke)
    cases = tuple(k for k in distribution.CASES if k not in SMOKE)
    for workload in sorted({k[0] for k in cases}):
        path = root / f"mechanisms-{workload}-{ref}"
        subset = isolation.points(root, "mechanisms", captures, directory=path, workload=workload)
        for k in subset.keys() & selected.keys():
            isolation.contrasts(subset[k], selected[k])
        selected = subset | selected
    revisions = {p["commit"] for p in selected.values()}
    require(len(revisions) == 1 and revisions.pop().startswith(ref), "supplementary revision")
    packet = root / f"extra-populations-{ref}.jsonl.xz"
    clocks = root / f"extra-physical-{ref}.json.xz"
    if lab is not None:
        pack_populations(lab, packet, cases)
        write_once(
            clocks,
            lzma.compress(serial([physical(lab, k) for k in clock_index.CASES if k not in SMOKE])),
        )
    result = populations(packet, selected, cases)
    extras = [k for k in clock_index.CASES if k not in SMOKE]
    docs = strict(lzma.decompress(clocks.read_bytes()))
    comparisons = [check_physical(doc, k, selected[k]) for doc, k in zip(docs, extras, strict=True)]
    return dict(physical=comparisons, levels=result)


def pack(lab: Path, root: Path, revision: str) -> None:
    diagnostics.projections(lab, root / "dense", revision, dot=True)
    target = root / "order"
    target.mkdir()
    for w in WORKLOADS:
        docs = []
        for key in SUITES["mechanisms"]:
            if key[0] != w:
                continue
            doc = physical(lab, key)
            check_physical(doc, key, parent(lab, key))
            docs.append(doc)
        write_once(target / (w + ".json.xz"), lzma.compress(serial(docs)))
    pack_populations(lab, root / "distribution.jsonl.xz", distribution.CASES)
    for label in ("smoke", "mechanisms"):
        write_once(
            root / (label + ".json.xz"),
            lzma.compress(serial(attribution.summarize(root / label, label))),
        )
    write_once(root / "g0.json.xz", lzma.compress(serial(rebuild(root, revision))))


def rebuild(root: Path, revision: str) -> dict:
    groups = isolation.evaluate(root)
    require(groups["revision"] == revision, "different isolation source")
    seen = set()
    studies = {label: isolation.points(root, label, seen) for label in ("smoke", "mechanisms")}
    for label in studies:
        report = attribution.summarize(root / label, label)
        require(
            report["revision"] == revision
            and serial(report) == lzma.decompress((root / (label + ".json.xz")).read_bytes()),
            "paired summary " + label,
        )
    base = studies["mechanisms"]
    for key, item in studies["smoke"].items():
        isolation.contrasts(base[key], item)
    selected = base | studies["smoke"]
    layers = []
    for w in WORKLOADS:
        keys = [k for k in SUITES["mechanisms"] if k[0] == w]
        records = strict(lzma.decompress((root / "order" / (w + ".json.xz")).read_bytes()))
        for key, doc in zip(keys, records, strict=True):
            layers.append(check_physical(doc, key, selected[key]))
        uuids = {selected[k]["uuid"] for k in keys}
        projection_check.verify(
            root / "dense" / (w + ".jsonl.xz"),
            w,
            dot=True,
            revision=revision,
            devices=uuids,
            complete=True,
        )
    population = populations(root / "distribution.jsonl.xz", selected, distribution.CASES)
    return dict(isolation=groups, physical=layers, populations=population)


def accept(root: Path, revision: str) -> None:
    result = rebuild(root, revision)
    require(
        serial(result) == lzma.decompress((root / "g0.json.xz").read_bytes()), "stale G0 reduction"
    )
    missing = [
        (r["key"], name)
        for r in result["isolation"]["rows"]
        for name, options in r["clean_matches"].items()
        if not options
    ]
    require(not missing, f"no clean allocation match for {missing}")
    unstable = [
        row["key"]
        for row in result["physical"]
        if tuple(row["key"]) in clock_index.CASES and any(row["drift"].values())
    ]
    require(not unstable, f"unresolved timeline drift {unstable}")


def obligations(root: Path, name: str, revision: str) -> None:
    from inventory import release_links, required, validate

    ledger = strict((root / "ledger.json").read_bytes())
    validate(ledger, root)
    release_links(ledger, revision, name)
    need = required(name)
    missing = [
        item["id"]
        for section in ("tasks", "packages", "tests", "contracts")
        for item in ledger[section]
        if item["id"] in need and item["status"] != "PASS"
    ]
    require(not missing, "unresolved obligations " + ", ".join(missing))


def six(path: Path, smoke: Path, *, lab: Path | None = None) -> list:
    """An intermediate comparison cannot satisfy the 97-key trace requirement."""
    points = isolation.points(smoke.parent, "smoke", set(), directory=smoke)
    if lab is not None:
        records = [physical(lab, key) for key in SMOKE]
        data = lzma.compress(serial(records))
        require(len(data) <= 5_000_000, "oversized smoke clocks")
    else:
        data = path.read_bytes()
    output = []
    for key, doc in zip(SMOKE, strict(lzma.decompress(data)), strict=True):
        result = check_physical(doc, key, points[key])
        result["perturbation"] = [arm["perturbation"] for arm in doc["arms"]]
        output.append(result)
    if lab is not None:
        write_once(path, data)
    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", required=True, type=Path)
    parser.add_argument("--smoke", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--projections", action="store_true")
    args = parser.parse_args()
    reader = smoke_populations if args.projections else six
    print(reader(args.out, args.smoke, lab=args.lab))
