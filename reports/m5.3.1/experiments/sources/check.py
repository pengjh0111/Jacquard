"""Join actual activation issue packets with typed work, compact rows and all K pages."""

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from archive import serial, strict
from causality import analyze_arm
from evidence import require
from matrix import WORKLOADS

KINDS = ("stream", "packed", "resident")
SIZES = (1, 4, 16, 64)


def read(meta: dict, layer: int, records: np.ndarray, counts: np.ndarray) -> dict:
    w, _, b = meta["stamp"]["key"]
    kind = meta["stamp"]["activation"]
    h, inner, experts, k, shared = WORKLOADS[w]
    ids = np.asarray(meta["routes"][layer], dtype="<i4")
    require(
        ids.shape == (b, k)
        and hashlib.sha256(ids.tobytes()).hexdigest() == meta["traces"][layer]["ids"],
        "input route identity",
    )
    slots = defaultdict(list)
    for j, e in enumerate(ids.ravel().tolist()):
        require(0 <= e < experts, "illegal source expert")
        slots[e].append(j)
    cfg = meta["artifacts"][1]["record"]["resolved"]["compile"]
    pages = cfg["pool"]["page_k"]
    warps = meta["warps"]
    warp = np.repeat(np.arange(len(counts)), counts)
    ctas = warp // warps
    code = records["code"]
    value = records["value"]
    t = records["time"]

    def at(tag):
        return np.flatnonzero(code == tag)

    def packet(i, tag, count):
        require(
            i + count <= len(code)
            and warp[i] == warp[i + count - 1]
            and np.all(code[i : i + count] == tag),
            "truncated row packet",
        )
        return value[i : i + count].tolist()

    # Recover the exact inverse map for every packed slot. Publication is
    # logged after the counter operation and is not a consumer timestamp.
    packed = {}
    destinations = set()
    published = []
    for i in at(129):
        e = int(value[i])
        start = packet(i + 1, 130, 1)[0]
        end = i + 2
        while end < len(code) and code[end] == 131 and warp[end] == warp[i]:
            end += 1
        require(
            end > i + 2
            and end < len(code)
            and code[end] == 60
            and value[end] == e
            and warp[i] == warp[end],
            "pack completion",
        )
        published.append((int(t[i]), int(t[end])))
        for q, j in enumerate(value[i + 2 : end].tolist(), start):
            require(j in slots[e] and j not in packed and q not in destinations, "pack inverse")
            packed[j] = q
            destinations.add(q)
    active = {e: rows for e, rows in slots.items() if len(rows) <= 8}
    dense = {e: rows for e, rows in slots.items() if e not in active or kind == "packed"}
    needed = {s for rows in dense.values() for s in rows}
    require(
        set(packed) == needed and len(at(131)) == len(needed) and len(at(60)) == len(published),
        "pack domain",
    )
    for e, rows in dense.items():
        start = sum(len(a) for x, a in slots.items() if x < e)
        require(
            sorted(packed[j] for j in rows) == list(range(start, start + len(rows))),
            "pack offset",
        )
    issued = at(124)
    require(
        len(issued) > 0
        and len(issued) == len(at(125)) == len(at(126))
        and issued[-1] + 2 < len(code)
        and np.all(code[issued + 1] == 125)
        and np.all(code[issued + 2] == 126)
        and np.all(warp[issued] == warp[issued + 2]),
        "page issue packet",
    )
    order = np.lexsort((value[issued + 2], value[issued], ctas[issued]))
    issued = issued[order]
    chain = at(100)
    chain = chain[np.lexsort((value[chain], ctas[chain]))]
    lengths = (value[chain + 21] & 65535).astype(np.int64)
    starts = np.cumsum(lengths) - lengths
    require(len(issued) == int(lengths.sum()), "source page count")
    frames = np.repeat(chain, lengths)
    require(
        np.array_equal(ctas[frames], ctas[issued])
        and np.array_equal(value[frames], value[issued])
        and np.array_equal(
            value[frames + 3] + np.arange(len(issued)) - np.repeat(starts, lengths),
            value[issued + 2],
        ),
        "source ticket or K page",
    )
    require(np.all(t[issued] <= t[frames + 19]), "supply after drain")
    loads = {}
    for i in at(132):
        key = (int(ctas[i]), int(value[i]))
        require(key not in loads, "duplicate resident claim")
        loads[key] = i
    routes = {}
    observed = Counter()
    packet_sizes = Counter()
    allocations = set()
    claims = []
    domain = []
    owners = []
    placements = []
    for pos, i in enumerate(chain):
        row = value[i : i + 22].tolist()
        (
            ticket,
            unit,
            cta,
            first,
            part,
            parts,
            block,
            variant,
            strategy,
            event,
            output,
            delegated,
            n,
            offset,
            width,
            token,
            states,
        ) = row[:17]
        phase = row[21] >> 31
        expert = (row[21] >> 16) & 16383
        local = expert != experts
        projected = "stream" if phase or not local else kind if expert in active else "packed"
        require(
            not first
            and not part
            and parts == 1
            and (
                not local
                or (width, token, states) == ((8, 0, 1) if expert in active else (64, 128, 1))
            ),
            "activation geometry changed",
        )
        require(
            strategy == {"stream": 0, "packed": 3, "resident": 2}[projected], "activation selection"
        )
        total = len(slots[expert]) if local else b
        begin = sum(len(rows) for x, rows in slots.items() if x < expert) if local else 0
        require(
            n == min(width, total - block * width) and offset == begin + block * width,
            "source span",
        )
        source = 1 if phase or projected == "packed" else 2 if projected == "resident" else 0
        lo = starts[pos]
        count = lengths[pos]
        require(np.all(value[issued[lo : lo + count] + 1] == source), "wrong physical source")
        head = issued[lo]
        length = h if not phase else inner if local else shared
        require(count * pages[phase] == length, "source page extent")
        label = "hidden" if phase else projected if local else "shared"
        observed[label + "_units"] += 1
        observed[label + "_pages"] += int(count)
        observed["weight_tma_bytes"] += (token or 64 * states) * length * 2
        observed["weight_tma_tiles"] += (token or 64 * states) // 64 * (length // 64)
        if source == 1:
            require(packet(head + 3, 127, 1) == [offset], "TMA row address")
            packet_sizes[127] += 1
            observed[label + "_tma_bytes"] += n * length * 2
            observed[label + "_tma_boxes"] += length // 64
            observed["zero_bytes"] += (width - n) * length * 2
        if not source:
            tokens = packet(head + 3, 128, n)
            packet_sizes[128] += n
            if not local:
                require(tokens == list(range(offset, offset + n)), "shared row address")
            else:
                require(routes.setdefault((expert, block), tokens) == tokens, "changing gather row")
            observed[label + "_gather_bytes"] += n * length * 2
            observed["zero_bytes"] += (width - n) * length * 2
        if source == 2:
            allocations.add((cta, expert))
            load = loads.pop((cta, ticket), None)
            if load is not None:
                rows = packet(load + 1, 133, n)
                require(sorted(rows) == slots[expert] and t[load] <= t[i + 18], "resident row")
                packet_sizes[133] += n
                claims.append((cta, expert, ticket, rows))
                observed["resident_loads"] += 1
                observed["resident_gather_bytes"] += n * h * 2
                observed["zero_bytes"] += (width - n) * h * 2
        domain.append(
            (
                phase,
                expert,
                block,
                output,
                n,
                offset,
                width,
                token,
                states,
                part,
                parts,
                first,
                int(count),
            )
        )
        owners.append((domain[-1], cta))
        placements.append((domain[-1], delegated))
    for tag in (127, 128, 133):
        require(len(at(tag)) == packet_sizes[tag], "orphan address")
    for e, rows in slots.items():
        if e in active and kind == "stream":
            tokens = [v for j in range((len(rows) + 7) // 8) for v in routes[e, j]]
            require(sorted(tokens) == sorted(j // k for j in rows), "gather inverse")
    require(
        not loads and len(allocations) <= observed["resident_loads"] <= observed["resident_units"],
        "resident ownership",
    )
    observed["resident_allocations"] = len(allocations)
    observed["packed_write_bytes"] = len(packed) * h * 2
    observed["pack_span_ns"] = max((v[1] for v in published), default=0) - min(
        (v[0] for v in published), default=0
    )
    observed["pack_segments"] = len(published)
    observed["eligible_rows"] = sum(map(len, active.values()))
    return dict(
        counts=dict(observed),
        claims=sorted(claims),
        domain=hashlib.sha256(serial(sorted(domain))).hexdigest(),
        owners=hashlib.sha256(serial(sorted(owners))).hexdigest(),
        providers=hashlib.sha256(serial(sorted(placements))).hexdigest(),
        gathered=sorted((e, q, rows) for (e, q), rows in routes.items()),
        packed=sorted(packed.items()),
    )


def observe(path: Path, *, pilot: bool = False) -> dict:
    check = analyze_arm(path, pilot=pilot)
    meta = strict((path / "observation.json").read_bytes())
    details = []
    for layer in range(len(check["layers"])):
        with np.load(path / f"layer-{layer}.npz", allow_pickle=False) as f:
            details.append(read(meta, layer, f["records"], f["counts"]))
    return dict(meta=meta, summary=check, details=details)
