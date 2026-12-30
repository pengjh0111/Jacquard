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
from matrix import ATTRIBUTION, SMOKE, SUITES, WORKLOADS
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
    subset = isolation.points(root, "mechanisms", captures, directory=root / f"mechanisms-{ref}")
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


def graph_coverage(point: dict, catalog: dict) -> dict:
    """Do not infer a call's actual children from a separate qualifying graph."""
    from peers.catalog import identities
    from qualification import graph_nodes, tuning

    require(
        point["commit"] == catalog["commit"]
        and (point["gpu"]["name"], point["gpu"]["driver_version"]) == catalog["hardware"],
        "attribution admission hardware or revision",
    )
    missing = []
    calls = 0
    w, _, b = point["key"]
    for group, trial in point["groups"].items():
        for method, record in trial["admission"].items():
            run = record["run"]
            binding = "jq-default" if method.startswith("jq-") and method != "jq-r53" else method
            require(
                run["method"] == method
                and not catalog["rejected"][w][binding]
                and identities(run["identity"]) == catalog["bindings"][binding],
                "attribution admission binding",
            )
            if not method.startswith("jq-"):
                require(tuning(run, point["key"], method, point), "attribution tuning")
                if WORKLOADS[w][-1]:
                    require(run["shared"] == "sequential torch MLP", "attribution shared peer")
            if "nodes" not in run:
                missing.append([group, method])
            else:
                graph_nodes(run, method, b)
                calls += run["calls"]
    return dict(suite=point["suite"], key=point["key"], calls=calls, missing=missing)


def graph_faults(root: Path) -> None:
    from copy import deepcopy

    from archive import point_record
    from evidence import Reject
    from peers.catalog import classify

    catalog = classify((root / "qualification-8f61210.json.xz").read_bytes())
    with lzma.open(root / "smoke-8f61210/points-0000.jsonl.xz", "rb") as source:
        point = point_record(next(source))
    summary = graph_coverage(point, catalog)
    require(
        summary["calls"] == 0
        and len(summary["missing"]) == sum(len(g["admission"]) for g in point["groups"].values()),
        "missing graph observation count",
    )
    # Use a real successful release-admission capture as a node witness.
    # It belongs to its own graph and cannot repair a missing smoke call.
    raw = strict(lzma.decompress((root / "qualification-8f61210.json.xz").read_bytes()))
    observed = raw["jq-default"][0]
    stamp = observed["stamp"]
    probe = dict(
        suite="qualification",
        key=observed["key"],
        gpu=stamp["gpu"],
        commit=stamp["commit"],
        groups={"release": {"admission": {"jq-default": observed}}},
    )
    positive = graph_coverage(probe, catalog)
    require(positive["calls"] > 0 and not positive["missing"], "graph admission witness")
    extra = deepcopy(probe)
    nodes = extra["groups"]["release"]["admission"]["jq-default"]["run"]["nodes"]
    nodes[0].append(dict(type=2))
    try:
        graph_coverage(extra, catalog)
    except Reject as exc:
        require(
            str(exc) == "unexpected kernel, copy, memset or launch shape", "extra node diagnostic"
        )
    else:
        raise Reject("accepted extra admission node")
    for case, expected in (
        ("revision", "attribution admission hardware or revision"),
        ("identity", "attribution admission binding"),
        ("nodes", "graph node coverage"),
    ):
        trial = deepcopy(point)
        arm = trial["groups"]["construction"]["admission"]["jq-f0"]["run"]
        if case == "revision":
            trial["commit"] = "f" * 40
        elif case == "identity":
            arm["identity"]["extension"] = "0" * 64
        else:
            arm["nodes"] = []
        try:
            graph_coverage(trial, catalog)
        except Reject as exc:
            require(str(exc) == expected, "wrong graph admission diagnostic")
        else:
            raise Reject("accepted attribution mutation " + case)


def pack(lab: Path, root: Path, revision: str) -> None:
    write_once(root / "qualification.json.xz", (lab / "qualification.json.xz").read_bytes())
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
    from peers.catalog import classify

    raw = (root / "qualification.json.xz").read_bytes()
    catalog = classify(raw)
    if (root / "regression").exists():
        require(
            raw == (root / "regression/qualification.json.xz").read_bytes(),
            "different admission catalog",
        )
    studies = {label: isolation.points(root, label, seen) for label in ATTRIBUTION}
    coverage = [
        graph_coverage(studies[label][key], catalog)
        for label in ATTRIBUTION
        for key in SUITES[label]
    ]
    for label in ("smoke", "mechanisms"):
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
    return dict(isolation=groups, physical=layers, populations=population, graphs=coverage)


def accept(root: Path, revision: str) -> dict:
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
    absent = [(r["suite"], r["key"], r["missing"]) for r in result["graphs"] if r["missing"]]
    require(not absent, f"missing admission nodes in {len(absent)} points, first {absent[:1]}")
    require(
        all(r.get("launches", 0) > 0 for r in result["populations"]),
        "missing standalone projection controls",
    )
    return result


def obligations(root: Path, name: str, revision: str) -> None:
    from inventory import check, required

    ledger = strict((root / "ledger.json").read_bytes())
    check(root, revision=revision, gate=name)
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
