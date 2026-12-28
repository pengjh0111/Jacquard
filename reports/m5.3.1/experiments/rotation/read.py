"""Measure two-frame marker order without equating the epilogue with retirement."""

import argparse
import hashlib
import lzma
from pathlib import Path

import numpy as np
from archive import serial, strict, write_once
from causality import union
from clock_index import CASES, METHODS, check
from evidence import digest, require


def span(config: dict) -> int:
    pool = config["pool"]
    tokens = max(64 if v["family"] == "token" else v["N"] for v in config["variants"])
    size = pool["slot_bytes"] + tokens * max(pool["page_k"]) * 2
    require(
        config["fragments"]["capacity"] == 2 and size % pool["unit_bytes"] == 0, "rotation geometry"
    )
    return pool["window"] * (size // pool["unit_bytes"])


def frames(raw: Path, log: dict, layer: int) -> list:
    trace = log["traces"][layer]
    require(hashlib.sha256(raw.read_bytes()).hexdigest() == trace["digest"], "rotation source")
    with np.load(raw, allow_pickle=False) as data:
        r, counts = data["records"], data["counts"]
        require(
            len(r) == trace["events"] == int(counts.sum()) and int(counts.max()) <= log["capacity"],
            "truncated frames",
        )
        origin = int(data["stamps"][:, 0].min())
    cta = np.repeat(np.arange(len(counts)), counts) // log["warps"]
    marks = {}
    for k in (53, 73, 87, 92):
        selected = np.flatnonzero(r["code"] == k)
        marks[k] = {(int(cta[i]), int(r["value"][i]) - (k == 53)): int(i) for i in selected}
        require(len(selected) == len(marks[k]), "duplicate frame mark")
    require(
        marks[53].keys() == marks[73].keys() == marks[87].keys()
        and marks[92].keys() <= marks[53].keys(),
        "frame mark set",
    )
    rows = []
    for key, i in sorted(marks[53].items()):
        require(r["code"][i : i + 3].tolist() == [53, 88, 89], "missing frame allocation")
        times = [
            int(r["time"][marks[k][key]]) - origin if key in marks[k] else 0
            for k in (53, 73, 92, 87)
        ]
        rows.append([*key, int(r["value"][i + 1]), int(r["value"][i + 2]), *times])
    return rows


def reduce(rows: list, reserve: int, depth: int) -> dict:
    by_key = {}
    reversals = []
    reuse = []
    overlaps = 0
    for row in rows:
        c, t, base, stride, grant, chain, feed, free = row
        require(
            0 <= base
            and stride > 0
            and base + stride * depth <= 2 * reserve
            and 0 < grant <= chain <= free
            and (not feed or grant <= feed <= free),
            "rotation lifetime",
        )
        require(
            t >= 0 and (c, t) not in by_key and (t == 0 or (c, t - 1) in by_key), "frame sequence"
        )
        by_key[c, t] = row
        if not t:
            continue
        a = by_key[c, t - 1]
        require(a[4] <= grant and a[7] <= free, "unordered retirement")
        if t >= 2:
            older = by_key[c, t - 2]
            require(older[7] <= grant, "third frame live")
        if grant >= a[7]:
            continue
        overlaps += 1
        require(base + stride * depth <= a[2] or a[2] + a[3] * depth <= base, "frame alias")
        if base < reserve:
            require(a[2] >= reserve and base == 0, "rotation eligibility")
            reuse.append([a, row])
        if max(chain, feed) < max(a[5], a[6]):
            reversals.append([a, row])
    windows = [(max(b[5], b[6]), max(a[5], a[6])) for a, b in reversals]
    return dict(
        frames=len(rows),
        overlaps=overlaps,
        low=len(reuse),
        example=reuse[:1],
        reversed=len(windows),
        skew_union=union(windows),
        max_skew=max((b - a for a, b in windows), default=0),
        witness=[reversals[max(range(len(windows)), key=lambda i: windows[i][1] - windows[i][0])]]
        if windows
        else [],
    )


def build(root: Path, logs: list, revision: str) -> list:
    rows = []
    for index, (key, case) in enumerate(zip(CASES, logs, strict=True)):
        check(case, key, revision)
        for arm, log in zip(case["arms"], case["logs"], strict=True):
            cfg = log["artifacts"][1]["record"]["resolved"]["compile"]
            for layer, stat in enumerate(arm["layers"]):
                path = root / f"clocks-{index}" / arm["method"] / f"layer-{layer}.npz"
                items = frames(path, log, layer)
                obs = reduce(items, span(cfg), cfg["pool"]["window"])
                require(obs["frames"] == stat["chains"], "rotation denominator")
                rows.append(
                    dict(
                        index=index,
                        method=arm["method"],
                        layer=layer,
                        raw=log["traces"][layer]["digest"],
                        digest=hashlib.sha256(serial(items)).hexdigest(),
                        **obs,
                    )
                )
    return rows


def verify(path: Path, clocks: Path, revision: str) -> list:
    source = strict(lzma.decompress(clocks.read_bytes()))
    doc = strict(lzma.decompress(path.read_bytes()))
    require(
        doc["commit"] == revision
        and not doc["dirty"]
        and doc["command"] == "bash reports/m5.3.1/experiments/rotation/run.sh",
        "rotation identity",
    )
    rows = iter(doc["rows"])
    out = []
    for index, (key, case) in enumerate(zip(CASES, source, strict=True)):
        check(case, key, revision)
        for method, arm, log in zip(METHODS, case["arms"], case["logs"], strict=True):
            cfg = log["artifacts"][1]["record"]["resolved"]["compile"]
            for layer, stat in enumerate(arm["layers"]):
                r = next(rows, None)
                require(
                    r
                    and (r["index"], r["method"], r["layer"]) == (index, method, layer)
                    and r["raw"] == log["traces"][layer]["digest"]
                    and digest(r["digest"])
                    and r["frames"] == stat["chains"]
                    and 0 <= r["reversed"] <= r["overlaps"] <= r["frames"]
                    and 0 <= r["low"] <= r["overlaps"]
                    and 0 <= r["max_skew"] <= r["skew_union"] <= stat["duration"],
                    "rotation coverage",
                )
                for field, name in (("witness", "reversed"), ("example", "low")):
                    require(len(r[field]) == int(r[name] > 0), "rotation witness")
                    for a, b in r[field]:
                        require(a[0] == b[0] and a[1] + 1 == b[1], "adjacent tickets")
                        observed = reduce(
                            [[a[0], 0, *a[2:]], [b[0], 1, *b[2:]]], span(cfg), cfg["pool"]["window"]
                        )
                        require(
                            observed[name] == 1
                            and (field != "witness" or observed["max_skew"] == r["max_skew"]),
                            "rotation example",
                        )
                out.append(r)
    require(next(rows, None) is None, "extra rotation layer")
    return out


def faults() -> None:
    from evidence import Reject

    a = [0, 0, 0, 8, 100, 190, 0, 210]
    b = [0, 1, 24, 8, 110, 171, 180, 220]
    c = [0, 2, 0, 7, 215, 252, 0, 289]
    s = reduce([a, b, c], 24, 3)
    require(
        (s["overlaps"], s["low"], s["reversed"], s["max_skew"]) == (2, 1, 1, 10), "rotation fixture"
    )
    for row, field, value, reason in [
        (b, 7, 205, "unordered retirement"),
        (c, 4, 193, "third frame live"),
        (b, 2, 23, "frame alias"),
        (b, 6, 224, "rotation lifetime"),
    ]:
        fixture = [r.copy() for r in (a, b, c)]
        fixture[row[1]][field] = value
        try:
            reduce(fixture, 24, 3)
        except Reject as exc:
            if str(exc) != reason:
                raise
        else:
            raise Reject(f"accepted {reason}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--clocks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    data = build(args.lab, strict(lzma.decompress(args.clocks.read_bytes())), args.revision)
    output = dict(
        commit=args.revision,
        dirty=False,
        command="bash reports/m5.3.1/experiments/rotation/run.sh",
        rows=data,
    )
    write_once(args.out, lzma.compress(serial(output)))
    verify(args.out, args.clocks, args.revision)
