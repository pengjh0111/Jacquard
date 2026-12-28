"""Reconstruct the static-only price intervention and all 24 paired graph results."""

import base64
import hashlib
import itertools
import zlib
from pathlib import Path
from statistics import geometric_mean, median

import numpy as np
from bundle import read
from evidence import check_error, digest, numeric, require
from matrix import ROUTES
from protocols import get


def pair(data: dict, *, seed: int = 7301) -> dict:
    b = data["b"]
    internal = data["route"] == "natural"
    require(data["mode"] == ("internal" if internal else "external"), "shared entry")
    stamp = data["stamp"]
    require(
        stamp["driver"]
        == hashlib.sha256((Path(__file__).parent / "shared/sweep.py").read_bytes()).hexdigest()
        and stamp["seed"] == seed
        and not stamp["gpu"]["other_processes"],
        "shared provenance",
    )
    artifact = data["artifact"]
    doc = artifact["resolved"]
    limits, c, t = doc["limits"], doc["compile"], doc["runtime"]["tables"]
    require(
        doc["schema"] == 9 and c["dispatch"] == "direct" and len(c["entries"]) == 1,
        "shared schedule",
    )
    words = np.frombuffer(
        zlib.decompress(base64.b64decode(artifact["runtime"], validate=True)), dtype="<u4"
    )
    start = (
        12
        + c["kernel"]["threads"] // 32
        + 2 * (limits["workers"] - c["controllers"])
        + limits["max_tokens"]
        + 1
    )
    require(start == data["position"], "shared offset")
    simulated = words.copy()
    simulated[start + 1 : start + 5] = words[start + 6 * b + 1 : start + 6 * b + 5]
    hashes = [hashlib.sha256(v.tobytes()).hexdigest() for v in (simulated, words)]
    require(
        hashes == data["table_hashes"]
        and hashes[1] == artifact["files"]["runtime.bin"]
        and hashes[0] != hashes[1],
        "shared intervention",
    )
    prices = [v[start + 1 : start + 5].tolist() for v in (simulated, words)]
    width = c["entries"][0]["widths"][-1]
    i = 2 * c["variants"].index(dict(family="row", N=width, S=1))
    require(
        prices == data["prices"]
        and prices[1] == t["page_cost"][i : i + 2] + t["chain_fixed"][i : i + 2],
        "shared service",
    )
    identity = data["identity"]["identity"]
    n = len(identity["weights"])
    rotations = data["rotations"]
    require(n > 0 and [r["layer"] for r in rotations] == list(range(n)), "shared rotations")
    records, other = data["errors"]
    expected = set(itertools.product(range(2), range(2), range(n))) | {(2, 1, n - 1), (3, 1, n - 1)}
    require(
        records == other
        and len(records) == len(expected)
        and {tuple(r["index"]) for r in records} == expected,
        "shared graph admission",
    )
    for row in records:
        check_error(row, b, limits["hidden"])
        replay, _, layer = row["index"]
        require((row["x"] == identity["inputs"]["x"]["sha256"]) == (replay != 3), "shared X")
        if replay != 3:
            require(
                digest(row["output"]) and row["output"] == rotations[layer]["output"],
                "shared output",
            )
        if not internal:
            require(
                all(row[k] == identity["inputs"][k]["sha256"] for k in ("ids", "weights")),
                "shared external route",
            )
    changes = []
    for r in rotations:
        require(digest(r["units"]) and r["routed"], "shared domain")
        changes.append([sum(a != z for a, z in r["routed"]), len(r["routed"])])
        left, right = r["shared"]
        require(
            left and [(p, w) for p, _, w in left] == [(p, w) for p, _, w in right],
            "shared placement",
        )
        for leases, quote in zip(r["shared"], prices, strict=True):
            require({p for p, _, _ in leases} == {0, 1}, "shared phases")
            for p, cost, _ in leases:
                pages = limits["shared_intermediate" if p else "hidden"] // c["pool"]["page_k"][p]
                require(cost == pages * quote[p] + quote[p + 2], "shared lease")
    attempts = data["attempts"]
    require(1 <= len(attempts) <= 2, "shared attempt count")
    retry = True
    for attempt in attempts:
        require(retry and len(attempt["runs"]) == 4, "shared retry")
        samples = []
        for run in attempt["runs"]:
            require(
                run["warmup"] == 5 and run["calls"] == 2 * n and len(run["events_ms"]) == 50,
                "shared timing",
            )
            values = [v * 1000 / (2 * n) for v in run["events_ms"]]
            for x, y in zip(run["samples_us"], values, strict=True):
                numeric(x, y, "shared normalization")
                require(y > 0, "shared event")
            samples.append(values)
        drifts = [abs(median(samples[3 - j]) / median(samples[j]) - 1) for j in range(2)]
        require(drifts == attempt["drift"], "shared drift")
        retry = max(drifts) > 0.03
    require(not retry or len(attempts) == 2, "shared missing retry")
    old, new = [np.percentile(samples[j] + samples[3 - j], [10, 50, 90]).tolist() for j in range(2)]
    return dict(
        route=data["route"],
        b=b,
        changes=changes,
        attempts=len(attempts),
        drift=retry,
        proxy=old,
        actual=new,
        ratio=old[1] / new[1],
    )


def shared(path: Path, revision: str) -> list:
    files = read(path)
    records = [get(f, revision, files) for f in sorted(files) if f.name.endswith(".json.gz")]
    keys = set(itertools.product(ROUTES, (1, 4, 16, 64, 256, 1024)))
    require(
        len(records) == len(keys) and {(r["route"], r["b"]) for r in records} == keys,
        "shared key coverage",
    )
    require(len({r["stamp"]["uuid"] for r in records}) == 1, "shared UUID")
    return [pair(data) for data in records]


def repeated(path: Path, revision: str) -> list:
    files = read(path)
    records = [get(f, revision, files) for f in sorted(files) if f.name.endswith(".json.gz")]
    require(
        len(records) == len(ROUTES)
        and all(r["b"] == 1024 for r in records)
        and {r["route"] for r in records} == set(ROUTES),
        "repeated session domain",
    )
    require(len({r["stamp"]["uuid"] for r in records}) == 1, "repeated UUID")
    return [pair(r, seed=919) for r in records]


def describe(rows: list) -> None:
    for r in rows:
        print(
            r["route"],
            r["b"],
            r["changes"],
            *[round(r[k][1], 3) for k in ("proxy", "actual")],
            round(r["ratio"], 5),
            "drift" if r["drift"] else "",
        )
    counts = np.array([r["changes"] for r in rows])
    print(
        "First layer, all layers and retries",
        counts[:, 0, :].sum(axis=0),
        counts.sum(axis=(0, 1)),
        sum(r["attempts"] - 1 for r in rows),
    )
    for label, group in [("all", rows), ("stable", [r for r in rows if not r["drift"]])] + [
        (str(b), [r for r in rows if r["b"] == b]) for b in sorted({r["b"] for r in rows})
    ]:
        if group:
            values = [r["ratio"] for r in group]
            print(
                label,
                len(group),
                geometric_mean(values),
                sum(x > 1.03 for x in values),
                sum(x < 1 / 1.03 for x in values),
            )
