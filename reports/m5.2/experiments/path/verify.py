"""Independently enumerate packed unit partitions from the selected schedules."""

from bisect import bisect_right
from itertools import accumulate


def ceil(a, b):
    return -(-a // b)


def fill(demand, base):
    # Search the integer level directly, including arbitrary static vectors.
    lo, hi = min(base), max(base) + demand
    while lo < hi:
        level = (lo + hi) // 2
        if sum(max(0, level - x) for x in base) < demand:
            lo = level + 1
        else:
            hi = level
    return [min(demand, y) for y in accumulate(max(0, lo - x) for x in base)]


def check(p, s, counts):
    a = s["compile"]
    t = s["runtime"]["tables"]
    limits = s["limits"]
    workers = p["workers"]
    h = limits["hidden"]
    inner = limits["intermediate"]
    shared = limits["shared_intermediate"]
    valid = p["b"]
    pos = 0
    (strategy,) = t["strategy"]
    assert (
        strategy["kind"] == "packed" and strategy["token_rows"] == 128 and not s["runtime"]["phi"]
    )
    variant = next(
        i for i, v in enumerate(a["variants"]) if v["family"] == "token" and v["N"] == 128
    )
    totals = []
    token_prefix = [0, *accumulate(counts)]
    for down in (0, 1):
        k = a["pool"]["page_k"][down]
        ix = 2 * variant + down
        rate = t["page_cost"][ix]
        fixed = t["chain_fixed"][ix] + t["merge_cost"][ix]
        rows = (h if down else 2 * inner) // 128
        pages = (inner if down else h) // k
        blocks = [ceil(n, 64) for n in counts]
        unit = pages * rate + fixed
        total = rows * sum(blocks) * unit
        totals.append(total)
        static = t["static_load"][down : 2 * workers : 2]
        if shared:
            width = p["shared_width"]
            sh_blocks = ceil(valid, width)
            sh_rows = (h if down else 2 * shared) // 64
            sh_pages = (shared if down else h) // k
            sh_unit = sh_pages * rate + fixed
            for u in range(sh_rows * sh_blocks):
                owner = u % workers
                static[owner] += sh_unit
                block = u % sh_blocks
                desc = [
                    owner,
                    down,
                    len(counts),
                    u,
                    u + 1,
                    0,
                    sh_pages,
                    sh_blocks,
                    0,
                    1,
                    width,
                    sh_unit,
                    block,
                    min(width, valid - block * width),
                    block * width,
                    sh_rows,
                    0,
                    0,
                    1,
                    sh_pages,
                ]
                assert p["leases"][pos] == desc, (pos, desc, p["leases"][pos])
                pos += 1
        ends = fill(total, static)
        minimum = s["runtime"]["lease"]["min_per_worker"]
        target = next(v["cost"] for v in t["lease_target"] if v["end"] >= valid)
        goal = max(1, min(target, ceil(total, (workers + a["controllers"]) * minimum)))
        count = min(a["kernel"]["max_parts"], pages, ceil(unit, goal))
        while count > 1 and pages // count * rate * 65536 < unit * t["sigma"]:
            count -= 1
        stride = max(1, goal // unit)
        cursor = 0
        for e, span in enumerate(blocks):
            for start in range(0, rows * span, stride):
                end = min(rows * span, start + stride)
                block = start % span
                for part in range(count):
                    begin = pages * part // count
                    stop = pages * (part + 1) // count
                    cost = (stop - begin) * rate
                    if part == count - 1:
                        cost += fixed + (end - start - 1) * unit
                    owner = bisect_right(ends, cursor)
                    desc = [
                        owner,
                        down,
                        e,
                        start,
                        end,
                        begin,
                        stop,
                        span,
                        part,
                        count,
                        64,
                        cost,
                        block,
                        min(64, counts[e] - block * 64),
                        token_prefix[e] + block * 64,
                        rows,
                        0 if down else 3,
                        128,
                        1,
                        pages,
                    ]
                    assert p["leases"][pos] == desc, (pos, desc, p["leases"][pos])
                    cursor += cost
                    pos += 1
        assert cursor == total == ends[-1]
    assert pos == len(p["leases"])
    return totals


def randomized(root, inputs):
    import json
    import lzma
    from copy import deepcopy

    cases = set()
    descriptors = 0
    peak = 0
    with lzma.open(root / "random.jsonl.xz", "rt") as f:
        for p in map(json.loads, f):
            assert not p["stamp"]["dirty"] and p["stamp"]["seed"] == 21101
            cases.add((p["w"], p["b"]))
            source, _ = inputs[p["w"], "uniform", 1]
            cfg = deepcopy(source["schedule"])
            for section, update in p["update"].items():
                cfg["runtime"][section].update(update)
            check(p, cfg, p["counts"])
            descriptors += len(p["leases"])
            peak = max(peak, p["error"])
    assert len(cases) == 70
    print("randomized", len(cases), descriptors, peak)
