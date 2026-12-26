"""Expand routed leases into units and compare interval and element coverage."""

import json
import lzma
from functools import cache

from compare.workloads import SPECS
from jqbench import env


@cache
def elements(first, last, n, pages):
    return {i * n // (pages * 64) for i in range(64 * first, 64 * last)}


stamp = env.git_state() | {"command": "bash reports/m5.3/experiments/coverage/run.sh"}
rows = []
for point in map(json.loads, lzma.open("reports/m5.2/results/logical.jsonl.xz")):
    experts = json.loads(SPECS[point["w"]].read_text())["num_experts"]
    layout = {}
    writers = {}
    pred_before = pred_after = 0
    old = new = units = shrink = leases = 0
    lease_before = lease_after = merged_before = merged_after = 0
    for lease_id, row in enumerate(point["leases"]):
        (
            _,
            p,
            e,
            begin,
            end,
            first,
            last,
            blocks,
            part,
            parts,
            width,
            cost,
            block,
            count,
            offset,
            bands,
            strategy,
            token,
            states,
            pages,
        ) = row
        if e == experts:
            continue
        if not p:
            assert layout.setdefault(e, (bands, parts, blocks)) == (bands, parts, blocks)
            for u in range(begin, end):
                writers.setdefault((e, u % blocks, u // blocks), []).append(lease_id)
            continue
        n, s, b = layout[e]
        assert b == blocks and 0 <= first < last <= pages
        lo = first * n // pages
        hi = (last * n + pages - 1) // pages
        # Independent element enumeration, using the native 64-wide K pages.
        coverage = elements(first, last, n, pages)
        assert coverage == set(range(lo, hi))
        block_set = {i % blocks for i in range(begin, end)}
        pred_before += len({x for b in block_set for h in range(n) for x in writers[e, b, h]})
        pred_after += len({x for b in block_set for h in range(lo, hi) for x in writers[e, b, h]})
        old += n * s * (end - begin)
        new += (hi - lo) * s * (end - begin)
        lease_before += n * s
        lease_after += (hi - lo) * s
        merged_before += n
        merged_after += hi - lo
        units += end - begin
        leases += 1
        shrink += int(hi - lo < n)
    rows.append(
        dict(
            pred_before=pred_before,
            pred_after=pred_after,
            w=point["w"],
            route=point["route"],
            b=point["b"],
            units=units,
            leases=leases,
            shrink=shrink,
            old=old,
            new=new,
            lease_before=lease_before,
            lease_after=lease_after,
            merged_before=merged_before,
            merged_after=merged_after,
        )
    )
assert len({(r["w"], r["route"], r["b"]) for r in rows}) == 300
total = {
    k: sum(r[k] for r in rows)
    for k in (
        "pred_before",
        "pred_after",
        "leases",
        "units",
        "shrink",
        "old",
        "new",
        "lease_before",
        "lease_after",
        "merged_before",
        "merged_after",
    )
}
print(json.dumps(dict(stamp=stamp, source=point["stamp"], total=total, rows=rows)))
