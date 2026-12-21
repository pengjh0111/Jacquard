"""Post-count scheduling study. No measured launch intervals enter this estimator."""

import csv
import gzip
import json
import lzma
from collections import defaultdict
from functools import lru_cache
from heapq import heapreplace
from statistics import median

import numpy as np

from .verify import check, randomized


def measured(root):
    tables = {}
    with gzip.open(root / "cold6.jsonl.gz", "rt") as f:
        for x in map(json.loads, f):
            if "group" in x:
                for k, v in x["group"].items():
                    if k in {"write", "release", "sum", "arrival", "final"}:
                        tables[k] = (
                            v["axes"],
                            np.array(v["values"]).reshape([len(a) for a in v["axes"]]),
                        )
    groups = defaultdict(dict)
    with (root / "joint.csv").open() as f:
        for r in csv.DictReader(f):
            if int(r["inflight"]) == 1:
                key = tuple(int(r[k]) for k in ("depth", "frames", "sm"))
                n = int(r["pages"])
                groups[key][n] = n * float(r["chain_ns"])
    active = sorted({s for _, _, s in groups})

    @lru_cache(None)
    def service(depth, frames, sms, pages):
        durations = []
        for count in active:
            line = groups[depth, frames, count]
            assert min(line) <= pages <= max(line)
            durations.append(np.interp(pages, sorted(line), [line[k] for k in sorted(line)]))
        assert min(active) <= sms <= max(active)
        return float(np.interp(sms, active, durations))

    @lru_cache(None)
    def reduce(parts, n):
        if parts == 1:
            return 0.0, 0.0
        size = n * 64 * 4

        def quote(k):
            (p, b), v = tables[k]
            assert parts in p and size <= max(b)
            return float(np.interp(max(size, b[0]), b, v[p.index(parts)]))

        return quote("write") + quote("release"), quote("sum")

    @lru_cache(None)
    def combine(sms, k, shared, n):
        def quote(field):
            (s, b, choices, width), v = tables[field]
            assert k in choices and min(s) <= sms <= max(s) and min(b) <= n <= max(b)
            column = v[:, :, choices.index(k), width.index(64)]
            return np.interp(sms, s, [np.interp(n, b, line) for line in column])

        arrival = quote("arrival")
        return float(arrival + max(0.0, quote("final") - arrival) / (k + shared))

    return service, reduce, combine


def estimate(plan, source, row, costs, price):
    service, reduce, combine = price
    s = source["schedule"]
    expert = s["limits"]["experts"]
    counts = row["counts"] + [plan["b"]]
    shared = bool(s["limits"]["shared_intermediate"])
    k = s["limits"]["top_k"]
    depth = s["compile"]["pool"]["window"]
    frames = s["compile"]["fragments"]["capacity"]
    assert frames == 2 and s["compile"]["modes"][0]["mma_inflight"] == 1
    assert s["compile"]["pool"]["page_k"] == [64, 64]
    fixed = s["runtime"]["tables"]["chain_fixed"][-2:]
    slots = [[0.0] * frames for _ in range(plan["workers"])]
    collector = [0.0] * len(slots)
    control = [0.0] * len(slots)
    available = defaultdict(float)
    ready = costs["opening_ns"] + costs["packing_ns"]
    ends = []
    for phase in (0, 1):
        leases = [lease for lease in plan["leases"] if lease[1] == phase]
        active = len({lease[0] for lease in leases})
        pending = {}
        finish = 0.0
        # Keep the created lease order and only use the original owner.
        for owner, _, e, begin, end, lo, hi, blocks, part, parts, width, cost, *_ in leases:
            local = e == expert
            assert blocks == (counts[e] + width - 1) // width
            start = 0 if local else ready
            if phase:
                start = max(start, max(available[e, u % blocks] for u in range(begin, end)))
            if local:
                body = cost / (end - begin)
            else:
                body = service(depth, frames, active, hi - lo)
            ports = slots[owner]
            for u in range(begin, end):
                block = u % blocks
                live = min(counts[e] - width * block, width)
                write, merge = reduce(parts, live)
                issue = max(ports[0], start, control[owner])
                control[owner] = issue + (0 if local else fixed[phase])
                complete = control[owner] + body + write
                if parts > 1:
                    key = (e, u)
                    if not part:
                        pending[key] = [0.0, 0]
                    latest, num = pending[key]
                    assert part == num
                    pending[key] = [max(latest, complete), num + 1]
                    if part + 1 != parts:
                        heapreplace(ports, complete)
                        continue
                    complete = pending.pop(key)[0] + merge
                heapreplace(ports, complete)
                if phase:
                    panels = 1 if local else 2
                    charge = combine(active, k, shared, live) * panels
                    collector[owner] = max(collector[owner], complete) + charge
                    finish = max(finish, collector[owner])
                else:
                    available[e, block] = max(available[e, block], complete)
                    finish = max(finish, complete)
        assert not pending and finish > 0
        ends.append(finish)
    return dict(
        opening_us=ready / 1000,
        up_us=ends[0] / 1000,
        down_us=ends[1] / 1000,
        estimate_us=(costs["launch_ns"] + max(ends) + costs["exit_ns"]) / 1000,
    )


def run(root):
    inputs = {}
    with gzip.open(root / "final_admit.jsonl.gz", "rt") as f:
        for source in map(json.loads, f):
            for row in source["rows"]:
                inputs[source["w"], row["route"], row["b"]] = source, row
    randomized(root, inputs)
    price = measured(root)
    rows = []
    with lzma.open(root / "logical.jsonl.xz", "rt") as f:
        for p in map(json.loads, f):
            stamp = p["stamp"]
            w, r, b = key = (p["w"], p["route"], p["b"])
            source, row = inputs.pop(key)
            assert not stamp["dirty"] and source["stamp"]["commit"] == stamp["commit"]
            choices = [
                d
                for d in source["report"]["predictions"]
                if d["tokens"] == b and (r == "natural" or d["route"] == r)
            ]
            costs = {
                k: sum(x[k] for x in choices) / len(choices)
                for k in ("ns", "launch_ns", "opening_ns", "packing_ns", "exit_ns")
            }
            up, down = check(p, source["schedule"], row["counts"])
            rows.append(
                dict(
                    commit=stamp["commit"],
                    gpu=stamp["uuid"],
                    w=w,
                    route=r,
                    b=b,
                    leases=len(p["leases"]),
                    up_price=up,
                    down_price=down,
                    compiled_us=costs["ns"] / 1000,
                    **estimate(p, source, row, costs, price),
                )
            )
    assert len(rows) == 300 and not inputs
    # Join measurements only after all estimates have been finalized.
    with gzip.open(root / "revisions.jsonl.gz", "rt") as f:
        trials = {(v["w"], v["route"], v["b"]): v for v in map(json.loads, f)}
    for x in rows:
        y = trials[x["w"], x["route"], x["b"]]
        assert y["stamp"]["uuid"] == x["gpu"]
        x["actual_us"] = y["runs"][-1]["B"][1]
        for kind in ("compiled", "estimate"):
            x[kind + "_error"] = x[kind + "_us"] / x["actual_us"] - 1
    with (root / "conditional.csv").open("w") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for kind in ("compiled", "estimate"):
        errors = [x[kind + "_error"] for x in rows]
        abs_errors = sorted(map(abs, errors))
        print(
            "conditional",
            kind,
            median(abs_errors),
            abs_errors[269],
            max(abs_errors),
            median(errors),
            sum(v < 0 for v in errors),
        )
