"""Reconstruct common-budget and specialized contrasts independently of the CSV."""

import hashlib
import lzma
from pathlib import Path

from archive import check_suite, mechanism_keys, point_record, serial
from clock_index import identity
from evidence import Reject, require
from matrix import CEILINGS, GROUPS, SMOKE, SUITES


def points(
    root: Path,
    name: str,
    captures: set,
    *,
    directory: Path | None = None,
    workload: str | None = None,
) -> dict:
    directory = directory or root / name
    require(workload is None or name == "mechanisms", "unexpected isolation filter")
    keys = SUITES[name] if workload is None else mechanism_keys(workload)
    check_suite(directory, name, keys, 919)
    result = {}
    for file in sorted(directory.glob("points-*.jsonl.xz")):
        for line in lzma.decompress(file.read_bytes()).splitlines():
            point = point_record(line)
            for session in point["groups"].values():
                for row in session["admission"].values():
                    claim(captures, row["run"]["capture"])
                for attempt in session["attempts"]:
                    for _, uid in attempt["sequence"]:
                        claim(captures, uid)
            result[tuple(point["key"])] = point
    return result


def claim(captures: set, uid: str) -> None:
    require(isinstance(uid, str) and uid and uid not in captures, "cross-study capture reuse")
    captures.add(uid)


def work(item: dict) -> str:
    run = item["run"]
    plans = [
        {
            k: row[k]
            for k in (
                "layer",
                "ids",
                "output",
                "decomposition",
                "owner",
                "executor",
                "phases",
                "leases",
                "supply",
            )
        }
        for row in run["plans"]
    ]
    return hashlib.sha256(serial([run["identity"], plans, item["errors"]])).hexdigest()


def image(run: dict) -> dict:
    (kernel,) = run["artifact"]["resources"]
    (physical,) = run["physical"]
    resource = kernel["resources"]
    require(
        physical["registers"] == resource["registers"]
        and physical["dynamic"] == kernel["smem_bytes"]
        and physical["active"] > 0
        and all(
            type(resource[k]) is int and resource[k] >= 0
            for k in ("stack_bytes", "spill_load_bytes", "spill_store_bytes")
        ),
        "invalid assembler or occupancy evidence",
    )
    return (
        {k: physical[k] for k in ("active", "local", "barriers", "static", "dynamic")}
        | {k: kernel[k] for k in ("threads", "grid", "workers")}
        | resource
    )


def contrasts(point: dict, base: dict, prefix: str = "") -> dict:
    require(
        all(point[k] == base[k] for k in ("key", "commit", "seed", "layers", "uuid")),
        "resource experiment identity",
    )
    ratios = {}
    observations = {}
    for pair in ("construction", "selection"):
        group = prefix + pair
        session = point["groups"][group]
        attempt = session["attempts"][-1]
        methods = GROUPS[group]
        members = []
        for name in methods:
            row = session["admission"][name]
            run = row["run"]
            original = base["groups"][pair]["admission"][name]
            require(work(row) == work(original), "resource intervention changed work")
            source = original["run"]["artifact"]
            actual = run["artifact"]
            require(
                source["resolved"] == actual["resolved"]
                and all(
                    source["files"][f] == actual["files"][f]
                    for f in ("kernel.cu", "runtime.bin", "schedule.json")
                ),
                "resource intervention changed template",
            )
            entry = dict(
                method=name,
                ceiling=run["ceiling"],
                allocation=image(run),
                sass=run["physical"][0]["sass"],
                bytes=run["physical"][0]["cubin_bytes"],
                median=attempt["results"][name]["median"],
            )
            members.append(entry)
            if name == "jq-f1":
                observations[pair] = entry
        a, b = members
        matched = a["allocation"] == b["allocation"]
        flags = [c["resources"] for c in point["comparison"] if c["group"] == group]
        require(len(flags) == 2 * point["layers"] and all(flags) == matched, "allocation verdict")
        ratios[pair] = dict(
            ratio=b["median"] / a["median"],
            matched=matched,
            drift=attempt["drift"],
            arms=members,
        )
    first, second = observations.values()
    require(
        {k: v for k, v in first.items() if k != "median"}
        == {k: v for k, v in second.items() if k != "median"},
        "different F1 instructions",
    )
    ratios["F1b/F1a"] = second["median"] / first["median"]
    return ratios


def matches(arms: dict) -> dict:
    return {
        pair: [
            name for name, obs in arms.items() if obs[pair]["matched"] and not obs[pair]["drift"]
        ]
        for pair in ("construction", "selection")
    }


def evaluate(root: Path, *, original: bool = False, ref: str | None = None) -> dict:
    captures = set()
    names = ("smoke",) if original else ("smoke", *CEILINGS)
    data = {
        n: points(root, n, captures, directory=root / f"{n}-{ref}" if ref else None) for n in names
    }
    records = []
    revisions = set()
    for key in SMOKE:
        base = data["smoke"][key]
        revisions.add(base["commit"])
        arms = dict(native=contrasts(base, base), bounded=contrasts(base, base, "bounded-"))
        for label in names[1:]:
            arms[label] = contrasts(data[label][key], base)
        independent = matches(arms)
        records.append(
            dict(
                key=key,
                uuid=base["uuid"],
                arms=arms,
                clean_matches=independent,
                isolated=all(independent.values()),
            )
        )
    require(len(revisions) == 1, "mixed smoke revisions")
    if ref:
        require(next(iter(revisions)).startswith(ref), "resource study revision")
    return dict(
        revision=revisions.pop(), rows=records, isolated=sum(r["isolated"] for r in records)
    )


def join_clock(log: dict, arm: dict, point: dict) -> None:
    """Bind the separately instrumented image to its own ordinary sibling."""
    method = log["method"]
    label = "selection" if method == "jq-f2" else "construction"
    row = point["groups"][label]["admission"][method]
    run = row["run"]
    original = log["artifacts"][0]
    require(
        point["uuid"] == log["stamp"]["uuid"]
        and run["identity"] == log["identity"]
        and identity(run["identity"], row["errors"]) == arm["identity"],
        "timeline input or UUID",
    )
    require(
        run["physical"] == [original["physical"]]
        and run["artifact"]["resolved"] == original["record"]["resolved"]
        and all(
            run["artifact"]["files"][k] == original["record"]["files"][k]
            for k in ("kernel.cu", "runtime.bin", "schedule.json")
        ),
        "timeline ordinary executable",
    )
    for plan, trace in zip(run["plans"], arm["layers"], strict=True):
        require(
            plan["layer"] == trace["layer"] and plan["leases"] == trace["leases"],
            "timeline plan rotation",
        )


def faults() -> None:
    captures = set()
    claim(captures, "run")
    try:
        claim(captures, "run")
    except Reject as exc:
        require(str(exc) == "cross-study capture reuse", "wrong capture diagnostic")
    else:
        raise Reject("accepted reused capture")
    good = dict(matched=True, drift=[])
    changed = dict(good, matched=False)
    unstable = dict(good, drift=["jq-f1"])
    controls = dict(
        native=dict(construction=good, selection=unstable),
        bounded=dict(construction=changed, selection=good),
    )
    require(
        matches(controls) == dict(construction=["native"], selection=["bounded"]),
        "incorrect budget intervention",
    )
    controls["bounded"]["selection"] = changed
    require(not matches(controls)["selection"], "accepted mismatched or drifting budget")
