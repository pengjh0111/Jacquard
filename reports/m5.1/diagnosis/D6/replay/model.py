"""Event replay with frozen per-fragment services. No ownership algorithm is simulated."""

import csv
import gzip
import json
import lzma
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np

root = Path(os.getenv("JQ_DIAG", "."))
here = Path(__file__).parent


def mapping():
    import torch
    from jacquard.packer import pack

    # Gate and up are interleaved in groups of eight. Both land in
    # the same token-major output tile (N/2 hidden columns).
    x = torch.arange(256, dtype=torch.bfloat16).reshape(256, 1)
    cfg = dict(
        name="gate",
        shape=list(x.shape),
        dtype="bf16",
        group=8,
        layout="gate_up_interleave",
        tma=dict(rows=256, cols=1),
    )
    buf = pack(cfg, x, "cpu")[:, 0].float().tolist()
    for i in range(128):
        k = i // 8 * 16 + i % 8
        assert (buf[k], buf[k + 8]) == (i, i + 128)
        assert i // 64 == k // 128
    print("128 gate/up column pairs across two N=128 tiles passed")


def run(p):
    tag = p.stem
    r = json.loads(p.with_suffix(".json").read_text())
    w, b, route, case = r["w"], r["b"], r["route"], r["case"]
    if w not in ("W1", "W5") and b > 64:
        return
    with gzip.open(p) as f:
        plan = json.load(f)
    dest = root / "reduced/timeline" / tag
    leases = plan["leases"]
    W = plan["workers"]
    layers = plan["layer"]
    shared = layers["experts"]
    base = min(x["bootstrap_ns"] for x in plan["forecasts"])
    total = sum(e >= 0 for ids in plan["ids"] for e in ids)
    checks = {
        i: (a, b, n)
        for i, a, b, n in np.loadtxt(dest / "checks.csv", dtype=int, delimiter=",").tolist()
    }
    by = defaultdict(list)
    pending = [[] for _ in range(W)]
    for x in np.loadtxt(dest / "intervals.csv", dtype=int, delimiter=",").tolist():
        by[x[1]].append(x)
        pending[x[0]].append(x)
    # A lease log has a single publication maximum. Use the actual
    # h counter timestamp as the upper bound for grouped units.
    producers = defaultdict(list)
    deps = {}
    span = {}
    last = [0] * W
    first = [0] * W
    with (dest / "expert.csv").open("w") as f, (dest / "span.csv").open("w") as g:
        et = csv.writer(f, lineterminator="\n")
        ks = csv.writer(g, lineterminator="\n")
        for lease in leases:
            i = lease["id"]
            e = lease["expert"]
            owner = lease["executor"]
            blocks = lease["blocks"]
            width = lease["width"]
            if lease["projection"] == 0:
                last[owner] = max(last[owner], lease["end_ns"])
                out = (lease["token_rows"] or 64 * lease["states"]) // 2
                for u in range(lease["begin"], lease["end"]):
                    producers[e, u % blocks].append((i, u // blocks * out, (u // blocks + 1) * out))
                continue
            first[owner] = min(first[owner] or lease["issue_ns"], lease["issue_ns"])
            start = total if e == shared else lease["offset"] - lease["block"] * width
            q = {u % blocks for u in range(lease["begin"], lease["end"])}
            h = max(plan["hidden_ns"][start + j * width] for j in q)
            a = lease["page"] * plan["page_k"][1]
            z = lease["stop"] * plan["page_k"][1]
            allset = set()
            subset = set()
            for j in q:
                for pid, x, y in producers[e, j]:
                    allset.add(pid)
                    if x < z and y > a:
                        subset.add(pid)
            deps[i] = allset
            span[i] = subset
            assert subset and h
            done = max(leases[x]["end_ns"] for x in subset)
            # Completion after retirement is conservative. Counter
            # publication can precede end_ns, also for full spans.
            ready = max(leases[x]["publish_ns"] for x in subset)
            test, miss, n = checks[i]
            et.writerow(
                [
                    i,
                    e,
                    owner,
                    h - base,
                    lease["issue_ns"] - base,
                    lease["blocked_ns"] - base if lease["blocked_ns"] else 0,
                    test,
                    miss,
                    n,
                    by[i][0][8],
                    plan["pack_ns"][e] - base if e != shared and plan["pack_ns"][e] else 0,
                ]
            )
            ks.writerow(
                [
                    i,
                    a,
                    z,
                    len(subset),
                    len(allset),
                    h - base,
                    done - base,
                    h - done,
                    max(0, h - ready) if subset != allset else 0,
                ]
            )
    with (dest / "idle.csv").open("w") as f:
        for j, (a, b1) in enumerate(zip(last, first, strict=True)):
            print(
                j,
                a - base if a else 0,
                b1 - base if b1 else 0,
                max(0, b1 - a) if a and b1 else 0,
                sep=",",
                file=f,
            )
    cap = 1 if case == "default" else 2
    costs = defaultdict(list)
    launch = {}
    delay = defaultdict(list)
    planes = defaultdict(list)
    for sm, q in enumerate(pending):
        q.sort(key=lambda x: x[2])
        if not q:
            continue
        launch[sm] = min(x[6] for x in q)
        for j, x in enumerate(q):
            lid = x[1]
            if not costs[lid]:
                planes[x[3], sm].append(lid)
            costs[lid].append(x[7] - x[6])
            if j >= cap:
                delay[x[3], x[1] != q[j - cap][1]].append(max(0, x[6] - q[j - cap][7]))
    tau = {key: median(vals) for key, vals in delay.items()}
    measured = max(x[7] for q in pending for x in q)
    inputs = [
        w,
        b,
        route,
        case,
        W,
        cap,
        measured,
        round(1000 * r["single"]),
        list(launch.items()),
        [[int(i), int(j), v] for (i, j), v in tau.items()],
        [[phase, j, [[i, costs[i]] for i in seq]] for (phase, j), seq in planes.items()],
        [[i, sorted(allset), sorted(span[i])] for i, allset in deps.items()],
    ]
    return inputs


def replay(inputs):
    w, b, route, case, W, cap, measured, production, starts, delays, seqs, needs = inputs
    launch = dict(starts)
    tau = {(p, bool(k)): v for p, k, v in delays}
    planes = defaultdict(list)
    costs = {}
    phase = {}
    for p, j, seq in seqs:
        for i, d in seq:
            planes[p, j].append(i)
            costs[i] = d
            phase[i] = p
    deps = {i: a for i, a, b in needs}
    span = {i: b for i, a, b in needs}
    first = median(launch.values())

    def play(dep, striped=False, capacity=cap, look=cap):
        # A worker's event heap is represented by its sorted frame
        # availability times. The bipartite DAG permits exact evaluation
        # of all up completions before any dependent down release.
        slots = [[launch.get(i, first)] * capacity for i in range(W)]
        completed = {}
        up = [list(planes[0, j]) for j in range(W)]
        if striped:
            flat = sorted(i for q in up for i in q)
            up = [flat[j::W] for j in range(W)]

        def issue(w, i, release):
            free = slots[w]
            for k, dt in enumerate(costs[i]):
                free.sort()
                switch = tau.get((phase[i], not k), 0) if free[0] > launch.get(w, first) else 0
                free[0] = max(free[0], release) + switch + dt
                completed[i] = max(completed.get(i, 0), free[0])

        for j, q in enumerate(up):
            for i in q:
                issue(j, i, 0)
        release = {i: max(completed[x] for x in need) for i, need in dep.items()}
        for j in range(W):
            q = list(planes[1, j])
            while q:
                t = min(slots[j])
                segment = q[:look]
                i = next((x for x in segment if release[x] <= t), min(segment, key=release.get))
                q.remove(i)
                issue(j, i, release[i])
        return max(map(max, slots))

    pred = play(deps)
    error = pred / measured - 1
    row = dict(
        w=w,
        b=b,
        route=route,
        layout=case,
        measured_ns=measured,
        production_ns=production,
        model_ns=pred,
        error=error,
        eligible=int(abs(error) <= 0.15),
        k_ns=play(span),
        striped_ns=play(deps, True),
        both_ns=play(span, True),
        other_capacity_ns=play(deps, capacity=3 - cap),
        scan32_ns=play(deps, look=32),
    )
    return row


if __name__ == "__main__":
    if "--capture" in sys.argv or "--mapping" in sys.argv:
        mapping()
    archive = here / "services.jsonl.xz"
    if "--capture" in sys.argv:
        with ProcessPoolExecutor(8) as pool, lzma.open(archive, "wt") as f:
            for result in pool.map(run, sorted((root / "data/timeline").glob("*.gz"))):
                if result:
                    print(json.dumps(result, separators=(",", ":")), file=f)
    with lzma.open(archive, "rt") as f, (here / "trials.jsonl").open("w") as g:
        for line in f:
            print(json.dumps(replay(json.loads(line)), separators=(",", ":")), file=g)
