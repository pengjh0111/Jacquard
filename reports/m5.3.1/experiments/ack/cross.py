"""Check paired arrival withdrawals across dispatch modes and routing boundaries."""

import argparse
import copy
import itertools
import lzma
from pathlib import Path

from ack.pack import CROSS, collect, point
from ack.repeat import compress, expand
from archive import serial, write_once
from attribution import estimate
from driver_stamp import check
from evidence import Reject, require
from matrix import ROUTES, WORKLOADS, patch

DISPATCH = ("direct", "queue")


def compare(doc: dict, revision: str, dispatch: str, key: tuple) -> dict:
    stamp = doc["comparisons"]["wide"]["stamp"]
    check(stamp)
    require(
        stamp["request"] == patch("jq-f1" if dispatch == "direct" else "jq-f2"),
        "withdrawal request",
    )
    require(tuple(stamp["key"]) == key, "acknowledgement experiment key")
    measured = point(doc, revision, broad=True, dispatch=dispatch, route=key[1])
    a, b = [doc["arms"][k]["meta"]["artifacts"][0] for k in ("normal", "wide")]
    require(
        a["physical"]["sass"] != b["physical"]["sass"]
        and all(
            a["record"]["files"][field] == b["record"]["files"][field]
            for field in ("kernel.cu", "schedule.json", "runtime.bin", "input.mlir")
        ),
        "acknowledgement changed template or inactive",
    )
    resources = a["record"]["resources"] == b["record"]["resources"] and all(
        a["physical"][field] == b["physical"][field]
        for field in ("static", "dynamic", "active", "local", "registers", "barriers")
    )
    trials = measured["comparisons"]["wide"]
    counts = [measured["arms"][m]["counts"] for m in ("normal", "wide")]
    require(
        counts[0]["sum_tiles"] == 2 * counts[1]["sum_tiles"] > 0
        and counts[0]["input_panels"] == counts[1]["input_panels"]
        and counts[0]["rmw"] >= counts[1]["rmw"],
        "acknowledgement withdrawal",
    )
    return dict(
        key=key,
        dispatch=dispatch,
        uuid=stamp["uuid"],
        resources=resources,
        **trials,
        arrivals=[c["rmw"] for c in counts],
        ratio=trials["us"][0] / trials["us"][1],
    )


def faults(path: Path) -> None:
    # Exercise the new comparison with an archived Direct pair and a
    # synthetic harness stamp. The old run is never eligible for the study.
    with lzma.open(path, "rb") as source:
        doc = expand(next(source))[0]
    stamp = doc["comparisons"]["wide"]["stamp"]
    key, revision = tuple(stamp["key"]), stamp["commit"]
    for target in (
        stamp,
        *(arm[field]["stamp"] for arm in doc["arms"].values() for field in ("meta", "summary")),
    ):
        target.update(
            driver=revision, driver_dirty=False, driver_sha256="a" * 64, request=patch("jq-f1")
        )
    compare(doc, revision, "direct", key)
    for reason in (
        "withdrawal request",
        "acknowledgement experiment key",
        "acknowledgement changed template or inactive",
        "runtime digest",
        "incomplete withdrawal",
    ):
        bad = copy.deepcopy(doc)
        arm = bad["arms"]["wide"]["meta"]["artifacts"][0]
        if reason == "withdrawal request":
            bad["comparisons"]["wide"]["stamp"]["request"] = patch("jq-f2")
        elif reason == "acknowledgement experiment key":
            bad["comparisons"]["wide"]["stamp"]["key"][1] = "uniform"
        elif reason == "acknowledgement changed template or inactive":
            arm["physical"]["sass"] = bad["arms"]["normal"]["meta"]["artifacts"][0]["physical"][
                "sass"
            ]
        elif reason == "runtime digest":
            arm["record"]["files"]["runtime.bin"] = "1" * 64
        try:
            if reason == "incomplete withdrawal":
                experiment([bad], revision, key[0])
            else:
                compare(bad, revision, "direct", key)
        except Reject as exc:
            require(str(exc) == reason, "wrong withdrawal diagnostic " + str(exc))
        else:
            raise Reject("accepted " + reason)


def experiment(docs: list, revision: str, w: str) -> list:
    require(len(docs) == len(DISPATCH) * len(CROSS) * len(ROUTES), "incomplete withdrawal")
    rows = []
    pairs = {}
    for doc, (dispatch, route, b) in zip(
        docs, itertools.product(DISPATCH, ROUTES, CROSS), strict=True
    ):
        key = (w, route, b)
        row = compare(doc, revision, dispatch, key)
        arm = doc["arms"]["normal"]
        layers = arm["summary"]["layers"]
        info = arm["meta"]["identity"]
        stamp = arm["meta"]["stamp"]
        witness = (
            info,
            arm["summary"]["identity"],
            [(r["domain"], r["order"]) for r in layers],
            stamp["driver"],
            stamp["driver_sha256"],
        )
        require(pairs.setdefault(key, witness) == witness, "mismatched dispatch controls")
        rows.append(row)
    return rows


def read(path: Path, revision: str) -> dict:
    rows = []
    with lzma.open(path, "rb") as stream:
        for w, line in zip(WORKLOADS, stream, strict=True):
            rows.extend(experiment(expand(line), revision, w))
    groups = {}
    for dispatch in DISPATCH:
        for label in ("all", *ROUTES, *WORKLOADS, *CROSS):
            group = [
                r
                for r in rows
                if r["dispatch"] == dispatch and (label == "all" or label in r["key"])
            ]
            stable = [r["ratio"] for r in group if not r["drift"]]
            groups[f"{dispatch}/{label}"] = dict(
                all=estimate([r["ratio"] for r in group]),
                stable=estimate(stable),
                matched=estimate([r["ratio"] for r in group if r["resources"] and not r["drift"]]),
                improvements=sum(v > 1.03 for v in stable),
                losses=sum(v < 1 / 1.03 for v in stable),
            )
    return dict(revision=revision, rows=rows, groups=groups)


def pack(lab: Path, path: Path, revision: str) -> None:
    lines = []
    for w in WORKLOADS:
        docs = []
        for dispatch, route, b in itertools.product(DISPATCH, ROUTES, CROSS):
            root = lab / w / dispatch
            folder = root / "internal" if route == "natural" else root / "external" / route
            method = "jq-f1" if dispatch == "direct" else "jq-f2"
            docs.append(collect(folder / str(b), broad=True, method=method))
        raw = serial(docs)
        line = compress(raw)
        require(serial(expand(line)) == raw, "withdrawal round trip")
        experiment(docs, revision, w)
        lines.append(line)
    body = lzma.compress(b"\n".join(lines) + b"\n")
    require(len(body) <= 5_000_000, "oversized withdrawal")
    write_once(path, body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    pack(args.lab, args.out, args.revision)
    print(read(args.out, args.revision)["groups"])
