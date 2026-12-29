"""Read local claim streams independently of the CTA's allocation order."""

import hashlib
from pathlib import Path

import numpy as np
from archive import serial
from evidence import Reject, digest, require


def sequences(raw: Path, log: dict, trace: dict, layer: dict) -> dict:
    require(hashlib.sha256(raw.read_bytes()).hexdigest() == trace["digest"], "physical trace")
    with np.load(raw, allow_pickle=False) as f:
        records = f["records"]
        shards = np.repeat(np.arange(len(f["counts"])), f["counts"])
    warps = log["warps"]
    mask = np.isin(records["code"], [95, 73])
    events = records[mask]
    lane = shards[mask]
    require(
        len(events) == 2 * layer["chains"] > 0
        and warps % 4 == 0
        and not np.any(lane % 4)
        and np.all(lane[::2] == lane[1::2])
        and np.all(events["code"][::2] == 95)
        and np.all(events["code"][1::2] == 73)
        and np.all(events["value"][::2] == events["value"][1::2])
        and np.all((lane[1:] != lane[:-1]) | (events["time"][1:] >= events["time"][:-1])),
        "physical WG claim and completion",
    )
    # Record the order within each physical group directly from its log.
    # A ticket is just a join key. The execution streams need not agree.
    schedule = {}
    for shard, ticket in zip(lane[::2].tolist(), events["value"][::2].tolist(), strict=True):
        schedule.setdefault((shard // warps, shard % warps // 4), []).append(ticket)
    order = [[c, g, seq] for (c, g), seq in sorted(schedule.items())]
    positions = np.flatnonzero(records["code"] == 100)
    alloc = sorted(
        (
            int(shards[i]) // warps,
            int(records["value"][i]),
            int(records["value"][i + 20]),
            int(records["value"][i + 1]),
            int(records["value"][i + 4]),
        )
        for i in positions
    )
    require(hashlib.sha256(serial(alloc)).hexdigest() == layer["order"], "physical allocation")
    return dict(trace=trace["digest"], order=order)


def inspect(row: dict, trace: dict, layer: dict, warps: int, workers: int) -> str:
    require(row["trace"] == trace["digest"] and digest(row["trace"]), "foreign physical trace")
    groups = set()
    tickets = {}
    for c, g, items in row["order"]:
        require(
            type(c) is int
            and type(g) is int
            and 0 <= c < workers
            and 0 <= 4 * g < warps
            and (c, g) not in groups
            and items
            and all(type(i) is int and i >= 0 for i in items),
            "physical group",
        )
        groups.add((c, g))
        tickets.setdefault(c, []).extend(items)
    require(
        len(groups) == layer["distinct_executors"] > 0
        and sum(map(len, tickets.values())) == layer["chains"]
        and all(sorted(seq) == list(range(len(seq))) for seq in tickets.values()),
        "physical ticket coverage",
    )
    return hashlib.sha256(serial(row["order"])).hexdigest()


def observe(folder: Path, doc: dict) -> list:
    result = []
    for log, arm in zip(doc["logs"], doc["arms"], strict=True):
        result.append(
            [
                sequences(folder / log["method"] / f"layer-{i}.npz", log, trace, layer)
                for i, (trace, layer) in enumerate(zip(log["traces"], arm["layers"], strict=True))
            ]
        )
    return result


def compare(doc: dict, rows: list) -> dict:
    hashes = []
    for log, arm, entries in zip(doc["logs"], doc["arms"], rows, strict=True):
        kernel = log["artifacts"][1]["record"]["resources"][0]
        hashes.append(
            [
                inspect(row, trace, layer, log["warps"], kernel["workers"])
                for row, trace, layer in zip(entries, log["traces"], arm["layers"], strict=True)
            ]
        )
    a, b, c = hashes
    return dict(
        layers=len(a),
        same_physical_order=[
            sum(x == y for x, y in zip(u, v, strict=True)) for u, v in ((a, b), (b, c))
        ],
    )


def faults() -> None:
    trace = dict(digest="c" * 64)
    row = dict(trace=trace["digest"], order=[[0, 0, [0, 2]], [0, 1, [1]]])
    layer = dict(distinct_executors=2, chains=3)
    inspect(row, trace, layer, 8, 1)
    for bad, reason in (
        (dict(row, trace="d" * 64), "foreign physical trace"),
        (dict(row, order=[[0, 0, [0, 2]], [0, 1, [2]]]), "physical ticket coverage"),
        (dict(row, order=[[0, 0, [0, 2]], [0, 2, [1]]]), "physical group"),
    ):
        try:
            inspect(bad, trace, layer, 8, 1)
        except Reject as exc:
            require(str(exc) == reason, "physical fault diagnostic")
        else:
            raise Reject("accepted invalid WG sequence")
