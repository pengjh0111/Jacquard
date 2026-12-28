"""Lossless projection of per-warp identity packets, claims and single-row hits."""

import hashlib
import lzma
from pathlib import Path

import numpy as np
from archive import serial, strict, write_once
from causality import analyze_arm
from clock_index import identity
from evidence import check_replays, digest, require
from matrix import WORKLOADS


def extract(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as raw:
        rows = raw["records"]
        shards = np.repeat(np.arange(len(raw["counts"])), raw["counts"])
        packets = np.flatnonzero(rows["code"] == 100)
        values = rows["value"]
        result = {}
        for tag in (95, 118):
            selected = np.flatnonzero(rows["code"] == tag)
            pairs = np.column_stack((shards[selected], values[selected]))
            result[str(tag)] = pairs.astype("<u4").tobytes().hex()
        fields = [shards[packets], *(values[packets + i] for i in (*range(17), 20, 21))]
        result["units"] = np.column_stack(fields).astype("<u4").tobytes().hex()
        return result


def decode(packet: dict, meta: dict, layer: int) -> dict:
    def rows(key, width):
        return np.frombuffer(bytes.fromhex(packet[key]), dtype="<u4").reshape(-1, width).tolist()

    def selected(key):
        entries = rows(key, 2)
        result = set(map(tuple, entries))
        require(len(result) == len(entries), "duplicate physical claim or hit")
        return result

    claims, hits = selected("95"), selected("118")
    w, _, _ = meta["stamp"]["key"]
    _, _, experts, _, shared = WORKLOADS[w]
    mask = meta["stamp"]["probe"]
    cfg = meta["artifacts"][0]["record"]["resolved"]["compile"]
    warps = cfg["kernel"]["threads"] // 32
    grid = meta["artifacts"][0]["record"]["resources"][0]["grid"]
    units = rows("units", 20)
    orders, domains = [], []
    dot, single, other = [0, 0], [0, 0], [0, 0]
    for (
        shard,
        ticket,
        unit,
        owner,
        page,
        part,
        target,
        block,
        variant,
        strategy,
        event,
        row,
        delegated,
        count,
        offset,
        width,
        token,
        states,
        lease,
        desc,
    ) in units:
        phase, expert, pages = desc >> 31, (desc >> 16) & 0x3FFF, desc & 65535
        cta = shard // warps
        key = (shard, ticket)
        require(
            key in claims
            and cta == owner < grid
            and (expert < experts or (expert == experts and shared > 0))
            and pages
            and count
            and not desc & (1 << 30)
            and part < target
            and count <= width,
            "invalid physical identity",
        )
        claims.remove(key)
        k = cfg["pool"]["page_k"][phase]
        orders.append((cta, ticket, lease, unit, part))
        domains.append(
            (
                phase,
                expert,
                block,
                unit,
                part,
                target,
                page * k,
                (page + pages) * k,
                variant,
                strategy,
                event,
                row,
                offset,
                count,
                width,
                token,
                states,
                owner,
                delegated,
            )
        )
        if expert < experts:
            (single if count == 1 else other)[phase] += 1
        eligible = expert < experts and count == 1 and width == 8 and states == 1 and not token
        require(
            (key in hits) == bool(eligible and mask & (1 << phase)),
            "physical single-row eligibility",
        )
        if key in hits:
            hits.remove(key)
            dot[phase] += 1
    require(units and not claims and not hits, "orphan claim or hit")
    return dict(
        layer=layer,
        domain=hashlib.sha256(serial(sorted(domains))).hexdigest(),
        order=hashlib.sha256(serial(sorted(orders))).hexdigest(),
        chains=len(units),
        dot=dot,
        single=single,
        other=other,
    )


def check(entry: dict, method: str) -> tuple:
    meta = entry["meta"]
    stamp = meta["stamp"]
    info = meta["identity"]
    require(
        stamp["commit"] == info["commit"]
        and not stamp["dirty"]
        and not info["dirty"]
        and stamp["uuid"] == info["uuid"]
        and stamp["seed"] == 919
        and not stamp["pilot"]
        and info["valid"] == stamp["key"][2]
        and method == meta["method"],
        "packet origin",
    )
    check_replays(meta["errors"], info, stamp["key"])
    mask = stamp["probe"]
    require(
        all(
            a["record"]["resources"][0].get("probe_single_row", 0) == mask
            for a in meta["artifacts"]
        ),
        "stale probe mask",
    )
    layers = []
    for i, (trace, packet) in enumerate(zip(meta["traces"], entry["packets"], strict=True)):
        expected = next(e for e in meta["errors"] if e["index"] == [0, 0, i])
        require(
            trace["layer"] == i
            and digest(trace["digest"])
            and 0 < trace["maximum"] <= meta["capacity"]
            and all(trace[k] == expected[k] for k in ("output", "ids")),
            "packet trace link",
        )
        layers.append(decode(packet, meta, i))
    require(layers and len(layers) == len(info["weights"]), "packet rotation")
    return meta, dict(stamp=stamp, identity=identity(info, meta["errors"]), layers=layers)


def pack(root: Path, destination: Path, revision: str) -> None:
    from single_row.check import ARMS, verify

    bundle = {}
    for method in ARMS:
        data = strict((root / f"{method}.json").read_bytes())
        require(data["stamp"]["commit"] == revision, "packet revision")
        blocks = []
        for mask in range(4):
            path = root / str(mask) / method
            full = analyze_arm(path)
            meta = strict((path / "observation.json").read_bytes())
            item = dict(
                meta=meta,
                packets=[extract(path / f"layer-{i}.npz") for i in range(len(full["layers"]))],
            )
            _, compact = check(item, method)
            for reduced, actual in zip(compact["layers"], full["layers"], strict=True):
                require(
                    all(actual[k] == v for k, v in reduced.items()),
                    "projection differs from raw trace",
                )
            blocks.append(item)
        bundle[method] = dict(data=data, blocks=blocks)
    raw = lzma.compress(serial(bundle), preset=5)
    require(len(raw) <= 5_000_000, "oversized single-row index")
    write_once(destination, raw)
    require(
        verify(destination) == strict(root.with_suffix(".json").read_bytes()),
        "changed single-row result",
    )
