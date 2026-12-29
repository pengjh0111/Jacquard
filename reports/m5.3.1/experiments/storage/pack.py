"""Audit native launch storage and paired, same-work withdrawals."""

import argparse
import base64
import copy
import hashlib
import lzma
import zlib
from pathlib import Path
from statistics import median

from archive import serial, strict, write_once
from causality import analyze_arm
from clock_index import identity
from evidence import Reject, check_replays, digest, numeric, require
from placement.check import paired

ARMS = ("base", "padded", "trimmed")
SIZES = (1, 4, 16, 64, 256)
COMPARISONS = {"code": ["base", "padded"], "reservation": ["padded", "trimmed"]}


def check(doc: dict, revision: str, *, pilot: bool = False) -> dict:
    pairs = doc["comparisons"]
    arms = doc["arms"]
    stamp = pairs["code"]["stamp"]
    key = stamp["key"]
    require(
        set(pairs) == set(COMPARISONS)
        and set(arms) == set(ARMS)
        and stamp == pairs["reservation"]["stamp"]
        and stamp["commit"] == revision
        and stamp["pilot"] == pilot
        and (pilot or not stamp["dirty"])
        and stamp["seed"] == 919
        and stamp["uuid"]
        and not stamp["gpu"]["other_processes"],
        "storage session",
    )
    info = arms["base"]["meta"]["identity"]
    n = len(info["weights"])
    require(
        n > 0
        and info["valid"] == key[2]
        and info["commit"] == revision
        and info["uuid"] == stamp["uuid"]
        and info["dirty"] == stamp["dirty"],
        "storage inputs",
    )
    base = arms["base"]["meta"]["artifacts"][0]["record"]
    schedule = base["resolved"]
    budget = schedule["compile"]["modes"][0]["resident_bytes"]
    smaller = copy.deepcopy(schedule)
    require(
        budget > 0 and schedule["runtime"]["ablation"]["strategy"] == "auto", "storage ablation"
    )
    for mode in smaller["compile"]["modes"]:
        require(mode["resident_bytes"] == budget, "mode reservation")
        mode["resident_bytes"] = 0
    for row in smaller["runtime"]["tables"]["strategy"]:
        require(row["kind"] != "resident", "selected resident range")
        row["resident_width"] = 0
    physical = {}
    for name in ARMS:
        arm = arms[name]
        meta = arm["meta"]
        summary = arm["summary"]
        require(
            meta["stamp"] == summary["stamp"] == stamp | dict(storage=name)
            and meta["identity"] == info
            and meta["method"] == summary["method"] == "jq-f1",
            "storage identity",
        )
        check_replays(meta["errors"], info, key)
        require(
            summary["identity"]
            == arms["base"]["summary"]["identity"]
            == identity(info, meta["errors"])
            and len(summary["layers"]) == len(meta["traces"]) == n,
            "storage outputs",
        )
        target = base["resources"][0]["smem_bytes"] - (budget if name == "trimmed" else 0)
        require(len(meta["artifacts"]) == 2, "storage images")
        for image in meta["artifacts"]:
            record = image["record"]
            use = image["physical"]
            (k,) = record["resources"]
            raw = zlib.decompress(base64.b64decode(record["runtime"], validate=True))
            require(
                record["resolved"] == (schedule if name == "base" else smaller)
                and record["files"]["runtime.bin"]
                == base["files"]["runtime.bin"]
                == hashlib.sha256(raw).hexdigest(),
                "storage service change",
            )
            require(
                k["smem_bytes"] == target == use["dynamic"]
                and use["active"] >= 1
                and use["local"] >= 0
                and use["registers"] == k["resources"]["registers"]
                and use["barriers"] > 0
                and digest(use["sass"])
                and use["instructions"]
                and digest(record["files"]["kernel.cubin"]),
                "storage resources",
            )
        normal = meta["artifacts"][0]
        kernel = normal["record"]["resources"][0]
        physical[name] = {
            field: normal["physical"][field]
            for field in (
                "static",
                "dynamic",
                "active",
                "local",
                "registers",
                "barriers",
                "cubin_bytes",
                "sass",
            )
        }
        physical[name].update(kernel["resources"])
        node = dict(
            type=0,
            name=kernel["name"],
            grid=[kernel["grid"], 1, 1],
            block=[kernel["threads"], 1, 1],
            dynamic=target,
        )
        require(meta["nodes"] == [[node]] * (2 * n), "storage node budget")
        for i, (trace, layer) in enumerate(zip(meta["traces"], summary["layers"], strict=True)):
            ref = arms["base"]["summary"]["layers"][i]
            result = next(r for r in meta["errors"] if r["index"] == [0, 0, i])
            require(
                trace["layer"] == layer["layer"] == i
                and digest(trace["digest"])
                and trace["output"] == result["output"]
                and trace["ids"] == result["ids"]
                and 0 < trace["maximum"] <= meta["capacity"]
                and trace["events"] > 0
                and layer["epoch"] > 0
                and layer["chains"] > 0
                and all(
                    layer[k] == ref[k] for k in ("domain", "order", "chains", "leases", "delegated")
                ),
                "storage work",
            )
        runs = meta["timing"]
        require(
            len(runs) == 6
            and summary["perturbation"]
            == [median(runs[i]["samples_us"] + runs[5 - i]["samples_us"]) for i in range(3)],
            "storage observation times",
        )
        for run in runs:
            require(
                run["warmup"] == 5
                and run["calls"] == 2 * n
                and len(run["events_ms"]) == len(run["samples_us"]) == 50,
                "storage sample count",
            )
            for ms, us in zip(run["events_ms"], run["samples_us"], strict=True):
                require(ms > 0, "storage raw time")
                numeric(us, ms * 1000 / (2 * n), "storage normalization")
    padded, trimmed = (arms[k]["meta"]["artifacts"][0] for k in ARMS[1:])
    require(
        padded["record"]["files"]["kernel.cubin"] == trimmed["record"]["files"]["kernel.cubin"]
        and physical["trimmed"]["sass"] == physical["padded"]["sass"]
        and physical["base"]["sass"] != physical["padded"]["sass"],
        "storage cubin isolation",
    )
    return dict(
        key=key,
        physical=physical,
        comparisons={
            name: paired(pairs[name], labels, 2 * n) for name, labels in COMPARISONS.items()
        },
    )


def verify(rows: list, revision: str) -> list:
    require(
        [row["comparisons"]["code"]["stamp"]["key"] for row in rows]
        == [[w, "natural", b] for w in ("W1", "W4", "W5") for b in SIZES],
        "storage population",
    )
    result = [check(row, revision) for row in rows]
    for problem in (
        "storage cubin isolation",
        "storage resources",
        "storage work",
        "storage service change",
    ):
        bad = copy.deepcopy(rows[0])
        arm = bad["arms"]["trimmed"]
        image = arm["meta"]["artifacts"][0]
        if problem == "storage cubin isolation":
            image["record"]["files"]["kernel.cubin"] = "f" * 64
        elif problem == "storage resources":
            image["physical"]["dynamic"] += 1024
        elif problem == "storage work":
            arm["summary"]["layers"][0]["domain"] = "stale"
        else:
            image["record"]["resolved"]["compile"]["modes"][0]["resident_bytes"] = 1024
        try:
            check(bad, revision)
        except Reject as exc:
            require(str(exc) == problem, "storage diagnostic")
        else:
            raise Reject("accepted " + problem)
    return result


def read(folder: Path, *, pilot: bool = False) -> dict:
    arms = {}
    for name in ARMS:
        path = folder / name / "jq-f1"
        arms[name] = dict(
            meta=strict((path / "observation.json").read_bytes()),
            summary=analyze_arm(path, pilot=pilot),
        )
    return dict(
        arms=arms,
        comparisons={k: strict((folder / (k + ".json")).read_bytes()) for k in COMPARISONS},
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lab", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--revision", required=True)
    args = p.parse_args()
    records = [read(args.lab / w / str(b)) for w in ("W1", "W4", "W5") for b in SIZES]
    data = lzma.compress(serial(records))
    require(len(data) <= 5_000_000, "storage evidence size")
    verify(strict(lzma.decompress(data)), args.revision)
    write_once(args.out, data)


if __name__ == "__main__":
    main()
