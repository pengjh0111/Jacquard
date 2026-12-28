"""Rebuild the traffic implied by the recorded calls without using the compiler cost model."""

import argparse
import base64
import copy
import hashlib
import lzma
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from archive import serial, strict, write_once
from clock_index import identity
from evidence import Reject, check_replays, digest, numeric, require
from matrix import WORKLOADS
from placement.check import paired
from sources.check import KINDS, SIZES, observe

WORK = ("W1", "W4", "W5")


def encoded(artifact: dict, kind: str) -> None:
    record = artifact["record"]
    plan = record["resolved"]
    raw = zlib.decompress(base64.b64decode(record["runtime"], validate=True))
    require(
        hashlib.sha256(raw).hexdigest() == record["files"]["runtime.bin"],
        "activation table checksum",
    )
    word = np.frombuffer(raw, dtype="<u4")
    cfg = plan["compile"]
    lim = plan["limits"]
    t = plan["runtime"]["tables"]
    require(plan["schema"] == 9 and len(cfg["entries"]) == 1 and word[3] == 65536, "activation ABI")
    offset = (
        12
        + cfg["kernel"]["threads"] // 32
        + 2 * (lim["workers"] - cfg["controllers"])
        + lim["max_tokens"]
        + 1
    )
    for low, high, width, token, label in (
        (1, 8, 8, 0, kind),
        (9, lim["record_stride"], 64, 128, "packed"),
    ):
        family = "token" if token else "row"
        matches = [
            v
            for v, desc in enumerate(cfg["variants"])
            if (desc["family"], desc["S"], desc["N"]) == (family, 1, token or width)
        ]
        require(len(matches) == 1, "activation tile binding")
        up = 2 * matches[0]
        source = {"packed": 3, "stream": 0, "resident": 2}[label]
        price = t["page_cost"][up] if source == 0 else t["up_source_cost"][up + int(source == 2)]
        fixed = [t["chain_fixed"][i] + t["merge_cost"][i] for i in (up, up + 1)]
        expected = [
            width | (1 << 16) | (source << 24),
            price,
            t["page_cost"][up + 1],
            *fixed,
            token,
        ]
        entries = word[offset + 6 * low : offset + 6 * (high + 1)].reshape(-1, 6)
        require(
            len(entries) == high - low + 1 and (entries == expected).all(),
            "activation service words",
        )


def reconstruct(detail: dict, meta: dict, i: int) -> Counter:
    stamp = meta["stamp"]
    w, _, b = stamp["key"]
    h, inner, experts, k, shared = WORKLOADS[w]
    cfg = meta["artifacts"][0]["record"]["resolved"]["compile"]
    kind = stamp["activation"]
    ids = np.asarray(meta["routes"][i], dtype="<i4")
    require(
        ids.shape == (b, k)
        and hashlib.sha256(ids.tobytes()).hexdigest() == meta["traces"][i]["ids"]
        and ids.min() >= 0
        and ids.max() < experts,
        "route digest",
    )
    totals = Counter()
    slots = {e: np.flatnonzero(ids.ravel() == e).tolist() for e in range(experts)}
    mappings = dict(detail["packed"])
    require(len(mappings) == len(detail["packed"]), "duplicate slot")
    gathers = {(e, j): t for e, j, t in detail["gathered"]}
    require(len(gathers) == len(detail["gathered"]), "duplicate gather")
    seen = set()
    resident = Counter()
    workers = meta["artifacts"][0]["record"]["resources"][0]["workers"]
    for cta, e, ticket, rows in detail["claims"]:
        require(
            0 <= cta < workers
            and ticket >= 0
            and (cta, ticket) not in seen
            and sorted(rows) == slots[e]
            and 0 < len(rows) <= 8
            and kind == "resident",
            "resident claims",
        )
        seen.add((cta, ticket))
        resident[e] += 1
    totals["resident_allocations"] = len({(cta, e) for cta, e, _, _ in detail["claims"]})
    cursor = 0
    for e, rows in list(slots.items()) + ([(experts, list(range(b)))] if shared else []):
        n = len(rows)
        if not n:
            continue
        if e == experts:
            label = "shared"
            width = cfg["entries"][0]["widths"][-1]
            d = shared
        elif n <= 8:
            label = kind
            width = 8
            d = inner
            totals["eligible_rows"] += n
        else:
            label = "packed"
            width = 64
            d = inner
        if label == "packed":
            require(
                set(rows) <= mappings.keys()
                and sorted(mappings.pop(j) for j in rows) == list(range(cursor, cursor + n)),
                "packed row set",
            )
            totals["packed_write_bytes"] += n * h * 2
        if label == "stream":
            require(
                (e, 0) in gathers and sorted(gathers.pop((e, 0))) == sorted(j // k for j in rows),
                "gather row set",
            )
        if e < experts:
            cursor += n
        blocks = (n + width - 1) // width
        out = 128 if width == 64 else 64
        for p, (length, rows_out) in enumerate(((h, 2 * d), (d, h))):
            source = "hidden" if p else label
            repetitions = rows_out // out
            units = blocks * repetitions
            page = cfg["pool"]["page_k"][p]
            totals[source + "_units"] += units
            totals[source + "_pages"] += units * (length // page)
            totals["weight_tma_bytes"] += rows_out * blocks * length * 2
            totals["weight_tma_tiles"] += rows_out // 64 * blocks * (length // 64)
            if source == "resident":
                require(0 < resident[e] <= units, "missing resident refill")
                totals["resident_loads"] += resident[e]
                repetitions = resident[e]
            if source in ("hidden", "packed"):
                totals[source + "_tma_boxes"] += units * (length // 64)
                totals[source + "_tma_bytes"] += n * repetitions * length * 2
            else:
                totals[source + "_gather_bytes"] += n * repetitions * length * 2
            totals["zero_bytes"] += (blocks * width - n) * repetitions * length * 2
    require(not mappings and not gathers, "extra rows")
    raw = Counter(detail["counts"])
    span = raw.pop("pack_span_ns")
    segments = raw.pop("pack_segments")
    require(
        (span > 0) == (segments > 0) == (totals["packed_write_bytes"] > 0) and segments <= b * k,
        "packing interval",
    )
    require(raw == totals, "activation request accounting")
    return totals


def check(doc: dict, revision: str, *, pilot: bool = False) -> dict:
    pair = doc["measurement"]
    stamp = pair["stamp"]
    require(
        stamp["seed"] == 919
        and stamp["commit"] == revision
        and stamp["pilot"] == pilot
        and (pilot or not stamp["dirty"])
        and stamp["uuid"]
        and not stamp["gpu"]["other_processes"],
        "source session",
    )
    values = []
    require(set(doc["arms"]) == set(KINDS), "source arms")
    for kind in KINDS:
        obs = doc["arms"][kind]
        meta = obs["meta"]
        info = meta["identity"]
        summary = obs["summary"]
        require(
            meta["stamp"] == summary["stamp"] == stamp | dict(activation=kind)
            and info["commit"] == revision
            and info["uuid"] == stamp["uuid"]
            and (pilot or not info["dirty"])
            and info["valid"] == stamp["key"][2]
            and meta["method"] == "jq-f1",
            "source provenance",
        )
        check_replays(meta["errors"], info, stamp["key"])
        require(identity(info, meta["errors"]) == summary["identity"], "source output binding")
        n = len(info["weights"])
        require(
            n
            == len(meta["routes"])
            == len(meta["traces"])
            == len(obs["details"])
            == len(summary["layers"])
            > 0,
            "source rotation count",
        )
        schedules = [a["record"]["resolved"] for a in meta["artifacts"]]
        require(len(schedules) == 2 and schedules[0] == schedules[1], "activation timing schedule")
        plan = schedules[0]
        tables = plan["runtime"]["tables"]
        small, large = tables["strategy"]
        require(
            plan["compile"]["dispatch"] == "direct"
            and tables["sigma"] == 65536
            and (small["end"], small["width"], small["kind"]) == (8, 8, kind)
            and (large["end"], large["width"], large["token_rows"], large["kind"])
            == (plan["limits"]["max_tokens"], 64, 128, "packed"),
            "activation schedule",
        )
        for artifact in meta["artifacts"]:
            encoded(artifact, kind)
        totals = Counter()
        for i, trace in enumerate(meta["traces"]):
            expected = next(r for r in meta["errors"] if r["index"] == [0, 0, i])
            detail = obs["details"][i]
            require(
                trace["layer"] == i
                and trace["events"] > 0
                and 0 < trace["maximum"] <= meta["capacity"]
                and digest(trace["digest"])
                and all(trace[k] == expected[k] for k in ("output", "ids"))
                and all(digest(detail[k]) for k in ("domain", "providers", "owners")),
                "source trace identity",
            )
            current = reconstruct(detail, meta, i)
            require(
                sum(v for k, v in current.items() if k.endswith("_units"))
                == summary["layers"][i]["chains"],
                "source unit count",
            )
            totals.update(current)
        rounds = meta["timing"]
        require(len(rounds) == 6, "source perturbation")
        for r in rounds:
            require(
                r["calls"] == 2 * n and r["warmup"] == 5 and len(r["events_ms"]) == 50,
                "source event count",
            )
            for ms, us in zip(r["events_ms"], r["samples_us"], strict=True):
                require(ms > 0, "source event")
                numeric(us, ms * 1000 / (2 * n), "source normalization")
        for i in range(3):
            numeric(
                summary["perturbation"][i],
                float(np.median(rounds[i]["samples_us"] + rounds[5 - i]["samples_us"])),
                "source perturbation median",
            )
        base = doc["arms"]["stream"]
        require(
            summary["identity"] == base["summary"]["identity"]
            and all(
                x["domain"] == y["domain"]
                for x, y in zip(obs["details"], base["details"], strict=True)
            ),
            "source changed computation",
        )
        same = {
            field: all(
                x[field] == y[field] for x, y in zip(obs["details"], base["details"], strict=True)
            )
            for field in ("owners", "providers")
        }
        physical = meta["artifacts"][0]["physical"]
        values.append(
            dict(
                kind=kind,
                counts=totals,
                **same,
                registers=physical["registers"],
                sass=physical["sass"],
                perturbation=summary["perturbation"],
            )
        )
    return dict(key=stamp["key"], arms=values, **paired(pair, list(KINDS), n * 2))


def faults(base: dict, revision: str, *, pilot: bool = False) -> None:
    check(base, revision, pilot=pilot)
    for reason in (
        "activation service words",
        "packed row set",
        "activation request accounting",
        "placement call count",
    ):
        row = copy.deepcopy(base)
        arm = row["arms"]["packed"]
        if reason == "activation service words":
            stale = base["arms"]["stream"]["meta"]["artifacts"][0]["record"]
            target = arm["meta"]["artifacts"][0]["record"]
            target["runtime"] = stale["runtime"]
            target["files"]["runtime.bin"] = stale["files"]["runtime.bin"]
        elif reason == "packed row set":
            slot, address = arm["details"][0]["packed"][0]
            arm["details"][0]["packed"][0] = [slot, address + 1]
        elif reason == "activation request accounting":
            arm["details"][0]["counts"]["packed_tma_bytes"] += 1
        else:
            row["measurement"]["attempts"][0][0]["events_ms"].pop()
        try:
            check(row, revision, pilot=pilot)
        except Reject as e:
            require(str(e) == reason, f"wrong source diagnostic {e}")
        else:
            raise Reject("accepted damaged source control " + reason)


def verify(doc: dict, revision: str, *, pilot: bool = False) -> list:
    require(
        [row["measurement"]["stamp"]["key"] for row in doc]
        == [[w, "natural", b] for w in WORK for b in SIZES],
        "source study population",
    )
    faults(doc[0], revision, pilot=pilot)
    return [check(row, revision, pilot=pilot) for row in doc]


def load(root: Path, *, pilot: bool = False) -> dict:
    return dict(
        measurement=strict((root / "comparison.json").read_bytes()),
        arms={kind: observe(root / kind / "jq-f1", pilot=pilot) for kind in KINDS},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "fresh activation archive")
    doc = [load(args.lab / w / str(b)) for w in WORK for b in SIZES]
    print(verify(doc, args.revision))
    data = lzma.compress(serial(doc))
    require(len(data) <= 5_000_000, "source study too large")
    write_once(args.out, data)


if __name__ == "__main__":
    main()
