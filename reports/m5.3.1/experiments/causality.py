"""Correlate frame tickets, contributors, queues and retirement within one physical invocation."""

import hashlib
from pathlib import Path
from statistics import median

import numpy as np
from archive import serial, strict
from evidence import check_replays, numeric, require
from matrix import WORKLOADS

PACKET = [*range(100, 117), 74, 75, 76, 77, 78]
SINGLE = {53, 58, 61, 62, 70, 71, 72, 73, 79, 80, 87, 91, 92, 94, 95, 96}
LEASE = {44, 45, 46, 47, 59}


def union(windows: list) -> int:
    end = total = 0
    for a, b in sorted(windows):
        require(0 < a <= b, "negative time interval")
        total += max(0, b - max(end, a))
        end = max(end, b)
    return total


def analyze(counts, stamps, records, meta: dict, layer: int) -> dict:
    trace = meta["traces"][layer]
    schedule = meta["artifacts"][1]["record"]["resolved"]
    cfg = schedule["compile"]
    w, route, b = meta["stamp"]["key"]
    h, inner, experts, top_k, shared_inner = WORKLOADS[w]
    warps = cfg["kernel"]["threads"] // 32
    grid = meta["artifacts"][1]["record"]["resources"][0]["grid"]
    require(
        warps == meta["warps"]
        and len(counts) == grid * warps
        and int(counts.min()) > 0
        and int(counts.max()) == trace["maximum"] <= meta["capacity"]
        and int(counts.sum()) == len(records) == trace["events"],
        "truncated timeline",
    )
    origin, exit_time = int(stamps[:, 0].min()), int(stamps[:, 8].max())
    require(
        stamps.shape == (grid, 9) and origin > 0 and (stamps[:, 8] >= stamps[:, 0]).all(),
        "CTA stamps",
    )
    times = records["time"].astype(np.int64)
    codes = records["code"]
    values = records["value"]
    require(origin <= int(times.min()) <= int(times.max()) <= exit_time, "timeline outside call")
    shards = np.repeat(np.arange(len(counts)), counts)
    ctas = shards // warps
    at = {
        code: np.flatnonzero(codes == code)
        for code in (*SINGLE, *LEASE, 1, 13, 16, 18, 19, 55, 56, 82, 84, 85, 86, 100, 118)
    }
    epochs = set(values[at[84]].tolist())
    for code in (1, 13, 16, 18, 19, 84, 85, 86):
        require(ctas[at[code]].tolist() == list(range(grid)), "CTA observation coverage")
    require(
        len(epochs) == 1
        and 0 not in epochs
        and (values[at[85]] == layer).all()
        and (values[at[86]] == b).all(),
        "invocation identity",
    )

    def by_id(code):
        pairs = {(int(ctas[i]), int(values[i]) - (code == 53)): int(i) for i in at[code]}
        require(len(pairs) == len(at[code]), f"repeated event {code}")
        return pairs

    events = {c: by_id(c) for c in SINGLE | LEASE}
    mask = meta["stamp"].get("probe", 0)
    require(
        mask in range(4)
        and all(
            a["record"]["resources"][0].get("probe_single_row", 0) == mask
            for a in meta["artifacts"]
        ),
        "projection dispatch mask",
    )
    dots = by_id(118)
    hits = [0, 0]
    single = [0, 0]
    other = [0, 0]
    keys = events[95].keys()
    require(keys and all(keys == events[c].keys() for c in (53, 73, 79, 87)), "frame coverage")
    require(
        events[70].keys() == events[71].keys()
        and events[72].keys() == events[80].keys() == events[96].keys(),
        "epilogue coverage",
    )
    require(events[94].keys() == events[91].keys() == events[92].keys(), "feed coverage")
    require(all(events[59].keys() == events[c].keys() for c in LEASE), "completion coverage")
    ready = {}
    for i in at[55]:
        ready[int(ctas[i]), int(values[i])] = int(times[i])
    epochs = next(iter(epochs))
    stages = {k: [] for k in ("issue", "supply", "mma", "epilogue", "release", "combine")}
    domains, orders = [], []
    merges = {}
    winners = {}
    readsets = []
    last = {}
    active = {}
    windows = {}
    blocks = {}
    lanes = {}
    depth = cfg["pool"]["window"]
    unit_bytes = cfg["pool"]["unit_bytes"]
    shared = []
    routed = []
    waiting = []
    earlier = 0
    capacity = cfg["fragments"]["capacity"]
    require(len(at[100]) == len(keys), "missing identity packet")
    seen = set()
    for pos in at[100]:
        i = int(pos)
        require(
            codes[i : i + len(PACKET)].tolist() == PACKET
            and shards[i] == shards[i + len(PACKET) - 1],
            "broken identity packet",
        )
        (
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
            v1,
            v2,
            v3,
            lease,
            desc,
        ) = map(int, values[i : i + len(PACKET)])
        cta = int(ctas[i])
        key = (cta, ticket)
        require(
            key in keys
            and key not in seen
            and ticket == v1 == v2 == v3
            and owner == cta
            and not desc & (1 << 30),
            "frame owner or ticket",
        )
        seen.add(key)
        phase = desc >> 31
        expert = (desc >> 16) & 0x3FFF
        pages = desc & 65535
        k = cfg["pool"]["page_k"][phase]
        lk = (cta, lease)
        require(
            lk in events[59]
            and lk in ready
            and 0 <= part < target
            and pages > 0
            and 0 < count <= width,
            "invalid unit",
        )
        require(expert < experts or (expert == experts and shared_inner > 0), "expert range")
        inner_dim = inner if expert < experts else shared_inner
        require(
            delegated <= 1
            and strategy < len(cfg["strategies"])
            and 0 < target <= cfg["kernel"]["max_parts"]
            and (page + pages) * k <= (inner_dim if phase else h)
            and offset + count <= (b * top_k if expert < experts else b),
            "unit bounds",
        )
        rows = token or 64 * states
        limit = h if phase else 2 * inner_dim
        require(rows and limit % rows == 0 and row < limit // rows, "output row")
        block_key = (phase, expert, block)
        shape = (offset, count, width, rows, limit // rows)
        require(blocks.setdefault(block_key, shape) == shape, "inconsistent block shape")
        lanes.setdefault(block_key, set()).add(row)
        require(key in events[91] if delegated else key not in events[91], "supplier mismatch")
        reserve = events[53][key]
        require(codes[reserve : reserve + 4].tolist() == [53, 88, 89, 90], "window descriptor")
        base, stride, parity = map(int, values[reserve + 1 : reserve + 4])
        tokens = 0 if cfg["strategies"][strategy] == "resident" else width
        expected_stride = ((rows + tokens) * k * 2 + unit_bytes - 1) // unit_bytes
        require(
            stride == expected_stride and parity < 1 << depth and base + stride * depth <= 64,
            "bad window",
        )
        claim = events[95][key]
        require(
            shards[claim] == shards[i] and shards[events[73][key]] == shards[i], "chain executor"
        )
        full, first, drain = map(int, times[i + 17 : i + 20])
        if expert < experts:
            if count == 1:
                single[phase] += 1
            else:
                other[phase] += 1
        eligible = expert < experts and count == 1 and width == 8 and states == 1 and not token
        require((key in dots) == bool(eligible and mask & (1 << phase)), "single-row coverage")
        if key in dots:
            hit = dots.pop(key)
            require(
                shards[hit] == shards[i] and times[claim] <= times[hit] <= full,
                "single-row executor",
            )
            hits[phase] += 1
        issue = int(times[events[59][lk]])
        selected = int(times[claim])
        reserved = int(times[reserve])
        epi = int(times[events[73][key]])
        free = int(times[events[87][key]])
        ticket_done = int(times[events[79][key]])
        complete = int(times[events[47][lk]])
        require(
            ready[lk]
            <= issue
            <= reserved
            <= selected
            <= full
            <= first
            <= drain
            <= epi
            <= free
            <= complete
            and epi <= ticket_done <= complete,
            "causal chain",
        )
        require(
            (cta, ticket - capacity) not in events[87]
            or times[events[87][cta, ticket - capacity]] <= reserved,
            "reuse before release",
        )
        windows[key] = (base, stride, parity, pages, reserved, free)
        if delegated:
            require(
                times[events[92][key]] <= free and shards[events[91][key]] != shards[i],
                "supplier still active",
            )
        (shared if expert == experts else routed).append(first)
        for name, pair in (
            ("issue", (reserved, selected)),
            ("supply", (selected, first)),
            ("mma", (first, drain)),
            ("epilogue", (drain, epi)),
            ("release", (epi, free)),
        ):
            stages[name].append(pair)
        if key in events[80]:
            stages["combine"].append((int(times[events[80][key]]), ticket_done))
        domain = (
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
        domains.append(domain)
        orders.append((cta, ticket, lease, unit, part))
        group = int(shards[i])
        if group in last:
            waiting.append((last[group][1], first))
        last[group] = (lease, drain)
        merge = (phase, expert, block, row)
        merges.setdefault(merge, []).append((part, target, page, page + pages))
        if key in events[70] or key in events[72]:
            require(merge not in winners, "multiple final writers")
            mark = events[70 if not phase else 72][key]
            winners[merge] = int(times[mark])
            if not phase:
                require(
                    drain <= winners[merge] <= times[events[71][key]] <= epi, "publication order"
                )
                span = token // 2 if token else states * 32
                active.setdefault((expert, block), []).append(
                    (row * span, (row + 1) * span, winners[merge])
                )
        if phase:
            readsets.append((expert, block, page * k, (page + pages) * k, ready[lk]))
    require(not dots, "orphan single-row execution")
    require(seen == keys and winners.keys() == merges.keys(), "missing final writer")
    for (phase, expert, block), shape in blocks.items():
        require(lanes[phase, expert, block] == set(range(shape[-1])), "missing output row")
        require(blocks[1 - phase, expert, block][:3] == shape[:3], "projection shape")
    for phase in (0, 1):
        for is_shared in (True, False):
            spans = sorted(
                (v[0], v[0] + v[1])
                for (proj, e, _), v in blocks.items()
                if proj == phase and (e == experts) == is_shared
            )
            end = b * top_k if not is_shared else (b if shared_inner else 0)
            require(
                all(lo == (spans[i - 1][1] if i else 0) for i, (lo, _) in enumerate(spans))
                and (spans[-1][1] if spans else 0) == end,
                "row address cover",
            )
    # Allocation tickets are serialized by the CTA control item. Only the
    # first storage unit of each page owns its mbarrier phase.
    phases, released = {}, {}
    for (cta, _ticket), (base, stride, parity, pages, reserved, free) in sorted(windows.items()):
        for slot in range(base, base + depth * stride):
            require(released.get((cta, slot), 0) <= reserved, "overlapping live pages")
            released[cta, slot] = free
        for j in range(depth):
            cell = (cta, base + stride * j)
            bit = (parity >> j) & 1
            require(phases.get(cell, 0) == bit, "page generation")
            phases[cell] = bit ^ (((pages + depth - 1 - j) // depth) & 1)
    for (phase, expert, _, _), parts in merges.items():
        ordered = sorted(parts)
        k = cfg["pool"]["page_k"][phase]
        stop = h if not phase else inner if expert < experts else shared_inner
        require(ordered[-1][-1] * k == stop, "split K endpoint")
        require(
            all(
                p == i and t == len(ordered) and lo == (ordered[i - 1][-1] if i else 0) and hi > lo
                for i, (p, t, lo, hi) in enumerate(ordered)
            ),
            "incomplete split",
        )
    for e, block, start, stop, acquire in readsets:
        marks = active[e, block]
        required = [t for a, b, t in marks if max(a, start) < min(b, stop)]
        require(required and max(required) <= acquire, "Down observed before publication")
        earlier += int(acquire < max(t for _, _, t in marks))
    intervals = {k: union(v) for k, v in stages.items()}
    total = union([p for v in stages.values() for p in v])
    duration = exit_time - origin
    first = min(routed)
    final = max(v[1] for v in stages["mma"])
    return dict(
        layer=layer,
        epoch=epochs,
        duration=duration,
        domain=hashlib.sha256(serial(sorted(domains))).hexdigest(),
        order=hashlib.sha256(serial(sorted(orders))).hexdigest(),
        chains=len(domains),
        **(dict(dot=hits, single=single, other=other) if "probe" in meta["stamp"] else {}),
        leases=len(events[59]),
        first=first - origin,
        shared=min(shared) - origin if shared else None,
        last=final - origin,
        tail=exit_time - final,
        earlier=earlier,
        down=len(readsets),
        unready=len(at[56]),
        first_issue=min(times[at[59]]).item() - origin,
        placement=min(times[at[13]]).item() - origin,
        last_notify=max(times[at[47]]).item() - origin,
        last_combine=max(t for _, t in stages["combine"]) - origin,
        first_pack_done=min(times[at[16]]).item() - origin,
        last_open=max(times[at[1]]).item() - origin,
        delegated=len(events[91]),
        distinct_executors=len(last),
        union=intervals,
        covered=total,
        uncovered=duration - total,
        gap_union=union(waiting),
        gaps=len(waiting),
        gap_p50=median(b - a for a, b in waiting) if waiting else None,
    )


def analyze_arm(root: Path, *, pilot: bool = False) -> dict:
    data = strict((root / "observation.json").read_bytes())
    stamp = data["stamp"]
    require(
        (pilot or not stamp["dirty"]) and stamp["uuid"] and stamp["seed"] == 919,
        "timeline provenance",
    )
    n = len(data["identity"]["weights"])
    require([t["layer"] for t in data["traces"]] == list(range(n)) and n > 0, "timeline layer set")
    info = data["identity"]
    require(
        root.name == data["method"]
        and info["commit"] == stamp["commit"]
        and info["uuid"] == stamp["uuid"]
        and info["valid"] == stamp["key"][2]
        and (pilot or not info["dirty"]),
        "timeline artifact identity",
    )
    check_replays(data["errors"], info, stamp["key"])
    layers = []
    for layer, trace in enumerate(data["traces"]):
        file = root / f"layer-{layer}.npz"
        require(hashlib.sha256(file.read_bytes()).hexdigest() == trace["digest"], "timeline digest")
        expected = next(r for r in data["errors"] if r["index"] == [0, 0, layer])
        require(
            (trace["output"], trace["ids"]) == (expected["output"], expected["ids"]),
            "timeline identity",
        )
        with np.load(file, allow_pickle=False) as content:
            layers.append(
                analyze(content["counts"], content["stamps"], content["records"], data, layer)
            )
    rounds = data["timing"]
    require(len(rounds) == 6, "timeline perturbation arms")
    for r in rounds:
        require(
            r["calls"] == 2 * n and r["warmup"] == 5 and len(r["events_ms"]) == 50,
            "timeline perturbation",
        )
        for ms, us in zip(r["events_ms"], r["samples_us"], strict=True):
            require(ms > 0, "invalid timing")
            numeric(us, ms * 1000 / r["calls"], "timeline normalization")
    return dict(
        stamp=stamp,
        method=data["method"],
        identity=hashlib.sha256(
            serial(
                [
                    info["inputs"],
                    info["weights"],
                    [(r["index"], r["ids"], r["output"]) for r in data["errors"]],
                ]
            )
        ).hexdigest(),
        layers=layers,
        perturbation=[
            median(rounds[i]["samples_us"] + rounds[5 - i]["samples_us"]) for i in range(3)
        ],
    )


def compare(root: Path, *, pilot: bool = False) -> list:
    arms = [analyze_arm(root / name, pilot=pilot) for name in ("jq-f0", "jq-f1", "jq-f2")]
    for row in arms:
        require(
            row["stamp"] == arms[0]["stamp"] and row["identity"] == arms[0]["identity"],
            "mixed timeline runs",
        )
        for before, after in zip(arms[0]["layers"], row["layers"], strict=True):
            require(
                before["domain"] == after["domain"] and before["order"] == after["order"],
                "timeline placement or local order",
            )
    return arms


def fault_checks(source: Path, *, pilot: bool = False) -> None:
    """Mutate a real trace and rehash it. A stale digest must not hide a missing check."""
    import shutil
    import tempfile

    from evidence import Reject

    analyze_arm(source, pilot=pilot)
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / source.name
        shutil.copytree(source, target)
        file = target / "layer-0.npz"
        meta = target / "observation.json"
        data = strict(meta.read_bytes())
        with np.load(file, allow_pickle=False) as content:
            raw = dict(content)
        file.unlink()
        try:
            analyze_arm(target, pilot=pilot)
        except FileNotFoundError as exc:
            require(exc.filename == str(file), "wrong missing trace")
        else:
            raise Reject("accepted missing trace")
        for tag, reason in (
            (90, "page generation"),
            (104, "invalid unit"),
            (85, "invocation identity"),
        ):
            changed = raw["records"].copy()
            i = int(np.flatnonzero(changed["code"] == tag)[0])
            changed["value"][i] ^= 1 if tag != 104 else 0xFFFF
            np.savez_compressed(file, **(raw | {"records": changed}))
            data["traces"][0]["digest"] = hashlib.sha256(file.read_bytes()).hexdigest()
            meta.write_bytes(serial(data))
            try:
                analyze_arm(target, pilot=pilot)
            except Reject as exc:
                require(str(exc) == reason, f"wrong trace diagnostic {exc}")
            else:
                raise Reject(f"accepted {reason}")
