"""Build and check an acknowledgement/retirement withdrawal from full-graph calls."""

import argparse
import copy
import lzma
from collections import Counter
from pathlib import Path
from statistics import median

from ack.check import read
from archive import serial, strict, write_once
from clock_index import identity
from evidence import Reject, check_replays, check_schedule, digest, numeric, require
from matrix import ROUTES, WORKLOADS, patch
from placement.check import paired

KINDS = ("normal", "wide", "tight", "joined")
SIZES = (1, 8, 16, 64, 256)
EXTENDED = (*SIZES, 512, 1024)
CROSS = (1, 64, 1024)


def verify_layer(detail: dict, layer: dict, key: tuple, kind: str, capacity: int) -> None:
    counts = detail["counts"]
    w, _, b = key
    h, _, _, k, shared = WORKLOADS[w]
    width = 128 if kind == "wide" else 64
    panels = b * (k + int(bool(shared))) * h // 64
    tickets = detail["tickets"]
    last = detail["last"]
    require(
        len(tickets) == capacity + 1
        and sum(tickets) == layer["chains"]
        and all(type(t) is int and t >= 0 for t in tickets)
        and (kind != "tight" or tickets[-1] == 0),
        "ticket distribution",
    )
    require(
        counts["sum_tiles"] == b * h // width
        and counts["routed"] == b * k * h // 64
        and counts.get("shared", 0) == b * bool(shared) * h // 64
        and counts["input_panels"] == panels
        and panels * 64 // width <= counts["rmw"] <= panels,
        "acknowledgement counts",
    )
    require(
        0 <= counts["split_winners"] <= detail["sums"] <= layer["down"]
        and 0 <= counts["released_before_done"] <= detail["sums"]
        and (kind != "joined" or counts["released_before_done"] == 0),
        "premature release",
    )
    require(
        digest(detail["digest"])
        and len(last) == 14
        and last[3] < last[4]
        and last[5] * last[6] >= last[8]
        and 0 < last[9] <= last[10] <= last[11] <= last[12]
        and last[13] > 0
        and (kind != "joined" or last[13] >= last[12]),
        "terminal ticket",
    )


def point(
    doc: dict,
    revision: str,
    *,
    pilot: bool = False,
    broad: bool = False,
    dispatch: str = "direct",
    route: str = "natural",
) -> dict:
    require(dispatch in ("queue", "direct") and route in ROUTES, "retirement control")
    method = "jq-f1" if dispatch == "direct" else "jq-f2"
    kinds = KINDS[:2] if broad else KINDS
    stamp = doc["comparisons"]["wide"]["stamp"]
    key = stamp["key"]
    require(
        stamp["pilot"] == pilot
        and stamp["commit"] == revision
        and (pilot or not stamp["dirty"])
        and stamp["uuid"]
        and not stamp["gpu"]["other_processes"]
        and stamp["seed"] == 919
        and key[1] == route,
        "retirement provenance",
    )
    require(
        set(doc["arms"]) == set(kinds) and set(doc["comparisons"]) == set(kinds[1:]),
        "retirement arms",
    )
    base = doc["arms"]["normal"]
    reference = base["summary"]
    schedule = base["meta"]["artifacts"][0]["record"]["resolved"]
    cfg = schedule["compile"]
    capacity = cfg["fragments"]["capacity"]
    require(cfg["dispatch"] == dispatch and capacity > 0, "retirement dispatch")
    n = len(reference["layers"])
    stats = {}
    for kind in kinds:
        arm = doc["arms"][kind]
        meta = arm["meta"]
        summary = arm["summary"]
        info = meta["identity"]
        require(
            meta["stamp"] == summary["stamp"] == stamp | dict(release=kind)
            and info == base["meta"]["identity"]
            and info["commit"] == revision
            and info["uuid"] == stamp["uuid"]
            and info["valid"] == key[2]
            and (pilot or not info["dirty"])
            and meta["method"] == summary["method"] == method,
            "retirement input",
        )
        check_replays(meta["errors"], info, key)
        require(("ids" in info["inputs"]) == (route != "natural"), "acknowledgement boundary")
        if "request" in stamp:
            require(stamp["request"] == patch(method), "retirement request")
        for artifact in meta["artifacts"]:
            check_schedule(
                dict(
                    artifact=artifact["record"],
                    patch=stamp.get("request", patch(method)),
                    source="manual",
                ),
                method,
            )
        require(
            identity(info, meta["errors"]) == reference["identity"] == summary["identity"]
            and len(info["weights"])
            == len(arm["traces"])
            == len(summary["layers"])
            == len(meta["traces"])
            == n
            > 0,
            "retirement output",
        )
        images = meta["artifacts"]
        require(
            len(images) == 2
            and all(
                a["record"]["resolved"] == schedule
                and a["physical"]["active"] > 0
                and digest(a["physical"]["sass"])
                for a in images
            ),
            "retirement schedule",
        )
        (kernel,) = images[0]["record"]["resources"]
        require(
            meta["nodes"]
            == [
                [
                    dict(
                        type=0,
                        name=kernel["name"],
                        grid=[kernel["grid"], 1, 1],
                        block=[kernel["threads"], 1, 1],
                        dynamic=kernel["smem_bytes"],
                    )
                ]
            ]
            * (2 * n),
            "retirement graph boundary",
        )
        totals = Counter()
        for i, (layer, detail, trace) in enumerate(
            zip(summary["layers"], arm["traces"], meta["traces"], strict=True)
        ):
            expected = next(r for r in meta["errors"] if r["index"] == [0, 0, i])
            original = reference["layers"][i]
            require(
                trace["layer"] == layer["layer"] == i
                and digest(trace["digest"])
                and 0 < trace["maximum"] <= meta["capacity"]
                and trace["events"] > 0
                and trace["output"] == expected["output"]
                and trace["ids"] == expected["ids"]
                and layer["epoch"] > 0
                and layer["domain"] == original["domain"]
                and layer["order"] == original["order"]
                and layer["chains"] == original["chains"]
                and layer["duration"] == layer["covered"] + layer["uncovered"]
                and 0 < layer["last_combine"] <= layer["duration"],
                "retirement domain",
            )
            verify_layer(detail, layer, key, kind, capacity)
            totals.update(detail["counts"])
            totals["last_credit"] += detail["tickets"][-1]
            totals["tickets"] += sum(detail["tickets"])
        rounds = meta["timing"]
        require(len(rounds) == 6, "retirement perturbation")
        for row in rounds:
            require(
                row["calls"] == 2 * n
                and row["warmup"] == 5
                and len(row["events_ms"]) == len(row["samples_us"]) == 50,
                "retirement samples",
            )
            for raw, us in zip(row["events_ms"], row["samples_us"], strict=True):
                require(raw > 0, "retirement event")
                numeric(us, raw * 1000 / (2 * n), "retirement normalization")
        require(
            summary["perturbation"]
            == [median(rounds[i]["samples_us"] + rounds[5 - i]["samples_us"]) for i in range(3)],
            "retirement medians",
        )
        stats[kind] = dict(
            counts=dict(totals),
            registers=images[0]["physical"]["registers"],
            perturbation=summary["perturbation"],
        )
    pairs = {}
    for label, measurement in doc["comparisons"].items():
        require(measurement["stamp"] == stamp, "retirement comparison stamp")
        pairs[label] = paired(measurement, ["normal", label], 2 * n)
    return dict(key=key, arms=stats, comparisons=pairs)


def verify(doc: list, revision: str, *, pilot: bool = False, broad: bool = False) -> list:
    expected = [
        (w, "natural", b)
        for w in (WORKLOADS if broad else ("W1", "W5"))
        for b in (EXTENDED if broad else SIZES)
    ]
    require(
        [tuple(r["comparisons"]["wide"]["stamp"]["key"]) for r in doc] == expected,
        "retirement population",
    )
    results = [point(r, revision, pilot=pilot, broad=broad) for r in doc]
    for message in (
        "premature release",
        "acknowledgement counts",
        "ticket distribution",
        "retirement domain",
    ):
        bad = copy.deepcopy(doc[0])
        arm = bad["arms"]["wide" if broad else "joined"]
        detail = arm["traces"][0]
        if message == "premature release":
            detail["counts"]["released_before_done"] = detail["sums"] + 1 if broad else 1
        elif message == "acknowledgement counts":
            detail["counts"]["sum_tiles"] += 1
        elif message == "ticket distribution":
            detail["tickets"][0] += 1
        else:
            arm["summary"]["layers"][0]["domain"] = "invalid"
        try:
            point(bad, revision, pilot=pilot, broad=broad)
        except Reject as exc:
            require(str(exc) == message, "retirement diagnostic")
        else:
            raise Reject("accepted " + message)
    return results


def collect(root: Path, *, pilot: bool = False, broad: bool = False, method: str = "jq-f1") -> dict:
    kinds = KINDS[:2] if broad else KINDS
    return dict(
        arms={k: read(root / k / method, pilot=pilot) for k in kinds},
        comparisons={k: strict((root / (k + ".json")).read_bytes()) for k in kinds[1:]},
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lab", type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--broad", action="store_true")
    args = p.parse_args()
    workloads = WORKLOADS if args.broad else ("W1", "W5")
    sizes = EXTENDED if args.broad else SIZES
    doc = [collect(args.lab / w / str(b), broad=args.broad) for w in workloads for b in sizes]
    payload = lzma.compress(serial(doc))
    require(len(payload) <= 5_000_000, "retirement size")
    verify(strict(lzma.decompress(payload)), args.revision, broad=args.broad)
    write_once(args.out, payload)


if __name__ == "__main__":
    main()
