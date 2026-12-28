"""Correlate combine and frame completion independently of ticket retirement."""

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from archive import serial, strict
from causality import analyze_arm
from evidence import require
from matrix import WORKLOADS


def events(folder: Path, meta: dict, layer: int) -> dict:
    w, _, b = meta["stamp"]["key"]
    change = meta["stamp"]["release"]
    h, _, experts, k, shared = WORKLOADS[w]
    cfg = meta["artifacts"][0]["record"]["resolved"]["compile"]
    capacity = cfg["fragments"]["capacity"]
    with np.load(folder / f"layer-{layer}.npz", allow_pickle=False) as data:
        records = data["records"]
        shards = np.repeat(np.arange(len(data["counts"])), data["counts"])
    ctas = shards // meta["warps"]
    tags = records["code"]
    values = records["value"]
    times = records["time"]

    def entries(tag):
        indices = np.flatnonzero(tags == tag)
        table = {(int(ctas[i]), int(values[i]) - int(tag == 53)): int(i) for i in indices}
        require(len(table) == len(indices), "duplicate release record")
        return table

    start = entries(53)
    release = entries(87)
    done = entries(79)
    publish = entries(72)
    begin = entries(80)
    require(
        start.keys() == release.keys() == done.keys() and publish.keys() == begin.keys(),
        "ticket population",
    )
    windows = Counter()
    for key, i in start.items():
        require(shards[i] == shards[i + 4] and tags[i + 4] == 134, "ticket occupancy packet")
        outstanding = int(values[i + 4])
        require(0 < outstanding <= capacity + int(change != "tight"), "ticket budget")
        windows[outstanding] += 1
        cta, q = key
        if q >= outstanding:
            require(times[done[cta, q - outstanding]] <= times[i], "reused unfinished ticket")
    units = {}
    for i in np.flatnonzero(tags == 100):
        units[int(ctas[i]), int(values[i])] = (
            (int(values[i + 21]) >> 16) & 16383,
            int(values[i + 10]),
            int(values[i + 12]),
            max(1, int(values[i + 15]) // 64),
            int(values[i + 4]),
            int(values[i + 5]),
        )
    require(units.keys() == start.keys(), "ticket links")
    result = Counter()
    schedule = []
    for key, i in begin.items():
        require(
            tags[i : i + 5].tolist() == [80, 81, 82, 135, 136] and shards[i] == shards[i + 4],
            "combine trace packet",
        )
        count, sums, panels, row = map(int, values[i + 1 : i + 5])
        e, output, n, span, part, parts = units[key]
        require(
            count == n and panels == span and row == output and sums <= panels * count,
            "combine view",
        )
        stamps = [int(times[j]) for j in (publish[key], i, i + 2, done[key])]
        require(stamps == sorted(stamps), "combine issue or completion")
        early = int(times[release[key]]) < stamps[-1]
        result["released_before_done"] += early
        result["sum_tiles"] += sums
        result["input_panels"] += panels * count
        first = panels * row
        credits = (first + panels - 1) // 2 - first // 2 + 1 if change == "wide" else panels
        result["rmw"] += count * credits
        result["split_winners"] += int(parts > 1)
        result["routed" if e < experts else "shared"] += count * panels
        schedule.append(
            (*key, e, part, parts, count, panels, row, sums, *stamps, int(times[release[key]]))
        )
    require(
        result["routed"] == b * k * (h // 64) and result["shared"] == b * bool(shared) * (h // 64),
        "combine contributions",
    )
    require(result["sum_tiles"] == b * (h // (128 if change == "wide" else 64)), "sum ownership")
    require(
        len(begin) == np.count_nonzero(tags == 82) == np.count_nonzero(tags == 135)
        and len(start) == np.count_nonzero(tags == 134),
        "extra retirement event",
    )
    return dict(
        counts=dict(result),
        tickets=[windows[i] for i in range(1, capacity + 2)],
        sums=len(begin),
        digest=hashlib.sha256(serial(schedule)).hexdigest(),
        last=max(schedule, key=lambda row: row[-2]),
    )


def read(folder: Path, *, pilot: bool = False) -> dict:
    meta = strict((folder / "observation.json").read_bytes())
    summary = analyze_arm(folder, pilot=pilot)
    traces = [events(folder, meta, i) for i in range(len(meta["traces"]))]
    return dict(meta=meta, summary=summary, traces=traces)
