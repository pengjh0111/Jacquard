"""Index the physical Direct attempt events and keep all normal Graph samples."""

import argparse
import lzma
from pathlib import Path
from statistics import median

import numpy as np
from archive import serial, strict, write_once
from causality import analyze_arm
from clock_index import CASES, identity
from evidence import check_replays, digest, numeric, require

CODES = (54, 55, 56, 59, 119)


def extract(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as raw:
        events = raw["records"]
        selected = np.isin(events["code"], CODES)
        shards = np.repeat(np.arange(len(raw["counts"])), raw["counts"])[selected]
        observations = events[selected]
        start = int(observations["time"].min())
        times = observations["time"] - start
        require(times.max() < 2**32 and start and len(shards) > 0, "retry timestamp range")
        return dict(
            start=start,
            counts=np.bincount(shards, minlength=len(raw["counts"])).tolist(),
            time=times.astype("<u4").tobytes().hex(),
            value=observations["value"].astype("<u4").tobytes().hex(),
            code=observations["code"].astype("u1").tobytes().hex(),
        )


def decode(data: dict, meta: dict, trace: dict) -> tuple:
    counts = np.array(data["counts"], dtype=np.int64)
    (kernel,) = meta["artifacts"][1]["record"]["resources"]
    n = int(counts.sum())
    require(
        len(counts) == kernel["grid"] * meta["warps"]
        and counts.min() >= 0
        and counts.max() <= trace["maximum"] <= meta["capacity"]
        and 0 < n <= trace["events"],
        "attempt capacity",
    )
    rows = np.empty(n, dtype=[("time", "<u8"), ("code", "u1"), ("value", "<u4")])
    for k in ("time", "value", "code"):
        col = np.frombuffer(bytes.fromhex(data[k]), dtype="u1" if k == "code" else "<u4")
        require(len(col) == n, "retry column size")
        rows[k] = col
    require(
        np.isin(rows["code"], CODES).all() and rows["time"].min() == 0 and data["start"] > 0,
        "invalid retry event",
    )
    rows["time"] += data["start"]
    return counts, rows


def reconstruct(entry: dict, retain: bool) -> tuple:
    from retries.check import sequence

    meta = entry["meta"]
    info, stamp = meta["identity"], meta["stamp"]
    require(
        meta["method"] == "jq-f1"
        and info["uuid"] == stamp["uuid"]
        and info["commit"] == stamp["commit"]
        and not info["dirty"]
        and stamp["seed"] == 919
        and meta["warps"] * 32 == meta["artifacts"][1]["record"]["resources"][0]["threads"],
        "retention provenance",
    )
    check_replays(meta["errors"], info, stamp["key"])
    layers = entry["layers"]
    results = []
    n = len(info["weights"])
    require(n == len(layers) > 0, "retention rotation")
    for i, (stats, packet, trace) in enumerate(
        zip(layers, entry["events"], meta["traces"], strict=True)
    ):
        expected = next(r for r in meta["errors"] if r["index"] == [0, 0, i])
        require(
            stats["layer"] == trace["layer"] == i
            and stats["epoch"] > 0
            and all(digest(stats[k]) for k in ("domain", "order"))
            and digest(trace["digest"])
            and all(trace[k] == expected[k] for k in ("ids", "output")),
            "retention trace identity",
        )
        counts, rows = decode(packet, meta, trace)
        results.append(sequence(counts, rows, meta["warps"], retain))
    rounds = meta["timing"]
    require(len(rounds) == 6, "retention clock observations")
    for a in rounds:
        require(
            a["calls"] == 2 * n and a["warmup"] == 5 and len(a["events_ms"]) == 50,
            "retention clock calls",
        )
        for us, ms in zip(a["samples_us"], a["events_ms"], strict=True):
            require(ms > 0, "retention event")
            numeric(us, ms * 1000 / (2 * n), "retention clock denominator")
    return (
        meta,
        dict(
            stamp=stamp,
            identity=identity(info, meta["errors"]),
            layers=layers,
            perturbation=[
                median(rounds[j]["samples_us"] + rounds[5 - j]["samples_us"]) for j in range(3)
            ],
        ),
        results,
    )


def pack(lab: Path, destination: Path, revision: str) -> None:
    from retries.check import verify

    require(lab.is_absolute() and not destination.exists(), "fresh retry archive")
    samples = []
    expected = []
    for i, key in enumerate(CASES):
        root = lab / f"retry-{i}"
        data = strict((root / "pairs.json").read_bytes())
        require(
            data["stamp"]["commit"] == revision and tuple(data["stamp"]["key"]) == key,
            "retry revision or case",
        )
        full = verify(root)
        require(full == strict(root.with_suffix(".json").read_bytes()), "stale direct reduction")
        arms = []
        for mask in range(2):
            path = root / str(mask) / "jq-f1"
            meta = strict((path / "observation.json").read_bytes())
            stats = analyze_arm(path)
            arms.append(
                dict(
                    meta=meta,
                    layers=stats["layers"],
                    events=[extract(path / f"layer-{k}.npz") for k in range(len(stats["layers"]))],
                )
            )
        samples.append(dict(data=data, arms=arms))
        expected.append(full)
    raw = lzma.compress(serial(samples), preset=6)
    require(len(raw) <= 5000000, "retry archive size")
    write_once(destination, raw)
    require(read(destination, revision) == expected, "retry reconstruction mismatch")


def read(source: Path, revision: str) -> list:
    from retries.check import verify

    records = strict(lzma.decompress(source.read_bytes()))
    result = []
    for key, entry in zip(CASES, records, strict=True):
        row = verify(source, bundle=entry)
        require(
            tuple(row["stamp"]["key"]) == key and row["stamp"]["commit"] == revision,
            "retry sample domain",
        )
        result.append(row)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    pack(args.lab, args.out, args.revision)
