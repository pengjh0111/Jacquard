"""Compact summaries of large traces, with independent timing samples and input identities."""

import argparse
import hashlib
import lzma
from pathlib import Path
from statistics import median

from archive import serial, strict, write_once
from causality import compare
from evidence import check_replays, digest, numeric, require
from matrix import SMOKE, WORKLOADS

CASES = (*SMOKE, ("W3", "hot:8", 1024))
METHODS = ("jq-f0", "jq-f1", "jq-f2")


def identity(inputs: dict, errors: list) -> str:
    return hashlib.sha256(
        serial(
            [
                inputs["inputs"],
                inputs["weights"],
                [(r["index"], r["ids"], r["output"]) for r in errors],
            ]
        )
    ).hexdigest()


def extract(lab: Path, index: int) -> dict:
    root = lab / f"clocks-{index}"
    arms = compare(root)
    require(strict((lab / f"timeline-{index}.json").read_bytes()) == arms, "stale clock reduction")
    logs = [strict((root / arm["method"] / "observation.json").read_bytes()) for arm in arms]
    return dict(arms=arms, logs=logs)


def check_intervals(stats: dict, shared: bool) -> None:
    # First and last activity need not be on the same chain or SM. Bound
    # the extrema by completed work without serializing unrelated CTAs.
    start = stats["first"]
    if shared:
        require(stats["shared"] is not None and stats["shared"] > 0, "shared clock")
        start = min(start, stats["shared"])
    else:
        require(stats["shared"] is None, "unexpected shared clock")
    spans = stats["union"]
    require(
        0 <= stats["first_issue"] <= start
        and stats["first"]
        <= stats["last"]
        <= stats["last_combine"]
        <= stats["last_notify"]
        <= stats["duration"]
        and 0 <= stats["placement"] <= stats["first"]
        and 0 <= stats["first_pack_done"] <= stats["first"]
        and 0 <= stats["last_open"] <= stats["duration"],
        "trace phase order",
    )
    require(
        spans.keys() == {"issue", "supply", "mma", "epilogue", "release", "combine"}
        and all(0 <= d <= stats["covered"] for d in spans.values())
        and stats["covered"] <= min(sum(spans.values()), stats["duration"])
        and spans["mma"] <= stats["last"] - start
        and stats["gaps"] == stats["chains"] - stats["distinct_executors"] >= 0
        and 0 <= stats["gap_union"] <= stats["last"] - start
        and (
            0 <= stats["gap_p50"] <= stats["gap_union"]
            if stats["gaps"]
            else stats["gap_p50"] is None and stats["gap_union"] == 0
        ),
        "trace interval union",
    )


def check(record: dict, key: tuple, revision: str) -> list:
    rows = record["arms"]
    require([row["method"] for row in rows] == list(METHODS), "timeline method set")
    stamp = rows[0]["stamp"]
    require(
        tuple(stamp["key"]) == key
        and stamp["seed"] == 919
        and stamp["commit"] == revision
        and not stamp["dirty"]
        and stamp["uuid"],
        "timeline version",
    )
    for row, log in zip(rows, record["logs"], strict=True):
        require(
            row["stamp"] == stamp == log["stamp"] and row["method"] == log["method"],
            "timeline linkage",
        )
        info, errors = log["identity"], log["errors"]
        require(
            row["identity"] == rows[0]["identity"] == identity(info, errors)
            and info["uuid"] == stamp["uuid"]
            and info["commit"] == revision
            and not info["dirty"],
            "timeline inputs",
        )
        check_replays(errors, info, key)
        n = len(info["weights"])
        require(n > 0 and len(row["layers"]) == len(log["traces"]) == n, "timeline rotation")
        require(
            len(log["artifacts"]) == 2
            and all(
                a["physical"]["active"] > 0 and digest(a["physical"]["sass"])
                for a in log["artifacts"]
            ),
            "timeline resources",
        )
        for layer, (trace, stats) in enumerate(zip(log["traces"], row["layers"], strict=True)):
            expected = next(r for r in errors if r["index"] == [0, 0, layer])
            base = rows[0]["layers"][layer]
            require(
                trace["layer"] == layer == stats["layer"]
                and trace["events"] > 0
                and 0 < trace["maximum"] <= log["capacity"]
                and digest(trace["digest"])
                and (trace["output"], trace["ids"]) == (expected["output"], expected["ids"]),
                "trace coverage",
            )
            require(
                stats["epoch"] > 0
                and stats["leases"] > 0
                and 0 < stats["down"] < stats["chains"]
                and stats["domain"] == base["domain"]
                and stats["order"] == base["order"]
                and digest(stats["order"])
                and digest(stats["domain"]),
                "trace work",
            )
            require(
                0
                < stats["first"]
                <= stats["last"]
                <= stats["duration"]
                == stats["last"] + stats["tail"]
                == stats["covered"] + stats["uncovered"]
                and 0 <= stats["earlier"] <= stats["down"]
                and 0 <= stats["delegated"] <= stats["chains"],
                "trace durations",
            )
            check_intervals(stats, bool(WORKLOADS[key[0]][-1]))
        runs = log["timing"]
        require(len(runs) == 6 and len(row["perturbation"]) == 3, "trace perturbation")
        for sample in runs:
            require(
                sample["calls"] == 2 * n
                and sample["warmup"] == 5
                and len(sample["events_ms"]) == 50,
                "trace sample count",
            )
            for raw, us in zip(sample["events_ms"], sample["samples_us"], strict=True):
                require(raw > 0, "trace event")
                numeric(us, raw * 1000 / (2 * n), "trace units")
        for j, value in enumerate(row["perturbation"]):
            numeric(
                value, median(runs[j]["samples_us"] + runs[5 - j]["samples_us"]), "trace medians"
            )
    return rows


def verify(file: Path, revision: str) -> list:
    entries = strict(lzma.decompress(file.read_bytes()))
    return [check(rec, key, revision) for rec, key in zip(entries, CASES, strict=True)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    require(args.lab.is_absolute() and not args.out.exists(), "fresh trace index")
    records = []
    for i, key in enumerate(CASES):
        data = extract(args.lab, i)
        check(data, key, args.revision)
        records.append(data)
    raw = lzma.compress(serial(records), preset=5)
    require(len(raw) <= 5000000, "timeline index size")
    write_once(args.out, raw)


if __name__ == "__main__":
    main()
