"""Join warp streams within a launch. Never subtract timestamps across launches."""

import csv
import gzip
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

root = Path(os.environ["JQ_DIAG"])
data = root / "data"
out = root / "reduced"
out.mkdir(exist_ok=True)
columns = {
    "step_overlap": "step samples covered total",
    "transitions": "sm k pub_observed group phase moved missed overlap ns "
    "tail control pickup first residual merge epi h combine complete "
    "progress notify inbox select ready cas expand prime publish feed_pickup "
    "ahead_ns covered_ns feed_group candidates ctrl_ns retire_ns",
    "items": "sm frame tokens atom sums ns",
    "opening_cta": "sm counts boot pack_rows pack launch result first_ctrl "
    "first_test cas page packed_ready first_chain scan1 scan2 scan3 scan4 "
    "scan5 load loop1 loop2 pack_start pack_end first_expert",
    "readiness": "sm warp lease start end ready",
    "packed": "expert plan_ns timing_ns",
    "rounds": "round samples candidates transfers mail sleep total",
    "exit": "notify controller reset_begin reset_end exit poll10 poll50 "
    "poll90 final_cta final_begin final_end",
    "moves": "lease source target transfer issue source_forecast "
    "forecast_gain predecessor source_estimate early",
    "bootstrap_calls": "sm cold hot",
    "intervals": "sm lease frame phase expert pages start end issue publish "
    "full mma first_check last_miss finish",
    "checks": "lease first last_miss count",
}


def process(path):
    r = json.loads(path.read_text())
    w, b, route, name = r["w"], r["b"], r["route"], r["case"]
    combine = path.parent.name == "D3"
    work = out / path.parent.name / path.stem
    work.mkdir(parents=True, exist_ok=True)
    if (work / "done").exists():
        return
    small = b in [1, 64, 1024] and route in ["natural", "uniform"]
    d1 = not combine and small and (w in ["W1", "W5"] or w == "W4" and name == "default")
    d4 = not combine and small and w in ["W1", "W5"] and name == "default"
    d8 = (
        not combine
        and w in ["W1", "W5"]
        and b in [1, 64, 1024]
        and route in ["natural", "zipf:1.2"]
        and name == "default"
    )
    log = path.with_suffix(".gz")
    store = log.exists() and not combine
    j = np.load(path.with_suffix(".npz"))
    stamps, a = j["t"], j["a"]
    origin = int(stamps[:, 0].min())
    stamps -= origin
    a[:, 1] -= origin
    nw = r["warps"]
    workers = len(stamps) - 1
    cfg = json.loads(
        (
            root
            / "art"
            / w
            / ("internal" if route == "natural" else "external")
            / r["n"]
            / "prod/schedule.json"
        ).read_text()
    )
    shared = cfg["limits"]["experts"]
    files = {}

    def write(file, *row):
        if file not in files:
            f = (work / (file + ".csv")).open("w")
            files[file] = (f, csv.writer(f, lineterminator="\n"))
        assert len(row) == len(columns[file].split()), file
        files[file][1].writerow(row)

    checks = defaultdict(lambda: [0, 0, 0])
    control = a[a[:, 2] == 65]
    first = np.full(workers + 1, 2**60)
    np.minimum.at(first, control[:, 0] // nw, control[:, 1])
    notif = int(a[a[:, 2] == 47, 1].max())
    polls = []
    overlap = defaultdict(lambda: [0, 0, 0])

    # Match control starts and ends by producer warp before dropping idle polls.
    def events(k):
        return a[a[:, 2] == k]

    if d1:
        start, retired, end = map(events, [65, 67, 66])
        assert np.array_equal(start[:, 0], end[:, 0]) and np.array_equal(start[:, 0], retired[:, 0])
        expanded = events(53)
        # Both arrays are ordered by warp then by local time.
        offset = int(a[:, 1].max()) + 1
        idx = (
            np.searchsorted(
                start[:, 0] * offset + start[:, 1], expanded[:, 0] * offset + expanded[:, 1]
            )
            - 1
        )
        services = {
            (int(w // nw), int(x - 1)): (
                int(end[j, 1] - start[j, 1]),
                int(retired[j, 1] - start[j, 1]),
            )
            for (w, t, k, x), j in zip(expanded, idx, strict=True)
            if j >= 0 and w == start[j, 0] and t < end[j, 1]
        }
    # Most events in a long launch are unsuccessful idle polls.
    a = a[~np.isin(a[:, 2], [65, 66, 67, 97])]
    pack = defaultdict(int)
    for _, t, _, e in a[a[:, 2] == 60].tolist():
        pack[e] = max(pack[e], t)
    if d4:
        with gzip.open(log) as f:
            plan = json.load(f)
        anchor = min(x["bootstrap_ns"] for x in plan["forecasts"])
        for e, t in enumerate(plan["pack_ns"]):
            if t or e in pack:
                write("packed", e, t - anchor if t else 0, pack[e])
    final = a[a[:, 2] == 19]
    last = final[final[:, 1].argmax()]
    edge = np.searchsorted(a[:, 0], np.arange(workers + 2) * nw)
    for sm in range(workers + 1):
        raw = a[edge[sm] : edge[sm + 1]]
        v = defaultdict(list)
        by = defaultdict(dict)
        # Keys 74..78 were emitted together by the elected chain leader.
        # The clock values for 74..76 were kept in registers until the drain.
        lease = {}
        desc = {}
        comb = {}
        result = {}
        source = {}
        for warp, t, k, x in raw.tolist():
            if k == 76:
                frame = x
            if k == 77:
                lease[frame] = x
            if k == 78:
                desc[frame] = ((x >> 31) & 1, (x >> 30) & 1, (x >> 16) & 16383, x & 65535)
            if k == 80:
                comb[warp] = (x, t)
            if k == 81:
                count = x
            if k == 82:
                frame, start = comb[warp]
                result[frame] = (count, x, t - start)
            if k == 83:
                expert = x
            if k == 62:
                source[x] = expert
            if k == 54:
                a0 = checks[x]
                a0[0] = min(t, a0[0] or t)
                a0[2] += 1
            if k == 56:
                checks[x][1] = max(checks[x][1], t)
            v[k].append((t, x, warp % nw))
            by[k][x] = min(by[k].get(x, t), t)

        def one(k, v=v):
            return min(v[k])[0] if v[k] else 0

        if d4 or (d1 and w == "W1"):
            if name == "repeat" and sm != workers:
                write("bootstrap_calls", sm, one(13) - one(1), one(14) - one(13))
            if name != "repeat":
                page, idx = min(
                    ((t, x) for t, x, _ in v[62] if source[x] != shared), default=(0, -1)
                )
                status = "controller" if sm == workers else "none"
                if v[63]:
                    t0 = one(63)
                    t1 = one(64)
                    status = "success" if min(v[64])[1] != -1 else "empty"
                    for k, why in [(56, "dependency"), (40, "window"), (42, "cas")]:
                        if any(t0 <= ts <= t1 for ts, x, g in v[k]):
                            status = why
                lid = lease.get(idx)
                write(
                    "opening_cta",
                    sm,
                    one(23),
                    one(13) - one(1),
                    len(v[60]),
                    one(16) - one(15),
                    one(17),
                    status,
                    int(first[sm]) if first[sm] < 2**60 else 0,
                    one(54),
                    by[43].get(lid, 0),
                    page,
                    pack[source[idx]] if idx >= 0 else 0,
                    one(75),
                    *[one(k + 1) - one(k) for k in [2, 4, 6, 9, 11, 1, 8, 10]],
                    one(15),
                    one(16),
                    source.get(idx, -1),
                )
                if d4:
                    for (begin, tested, g), (end, i, h, ok) in zip(
                        v[54],
                        sorted(
                            [(t, i, w, k == 55) for k in [55, 56] for t, i, w in v[k]],
                            key=lambda t: (t[2], t[0]),
                        ),
                        strict=True,
                    ):
                        assert g == h and i == tested
                        if not page or begin <= page:
                            write("readiness", sm, g, i, begin, end, int(ok))
        if sm == workers:
            if d8 or (d1 and w == "W1"):
                marks = sorted((t, k) for k in range(30, 39) for t, x, warp in v[k])
                rr = 0
                for t, k in marks:
                    if k == 30:
                        start = t
                        calc = mail = 0
                    if k == 31:
                        samples = t - start
                    if k == 32:
                        z = t
                    if k == 33:
                        calc += t - z
                    if k == 34:
                        sent = t
                    if k == 35:
                        mail += t - sent
                    if k == 36:
                        sleep = t
                    if k == 37:
                        write(
                            "rounds",
                            rr,
                            samples,
                            calc,
                            sleep - start - calc - samples - mail,
                            mail,
                            t - sleep,
                            t - start,
                        )
                        rr += 1
                write(
                    "exit",
                    notif,
                    one(38),
                    one(18),
                    one(19),
                    int(stamps[:, 8].max()),
                    *map(int, np.percentile(polls, [10, 50, 90])),
                    last[0] // nw,
                    int(a[(a[:, 2] == 18) & (a[:, 0] == last[0]), 1][0]),
                    last[1],
                )
            continue
        polls.append(one(18) - notif)
        if combine:
            for f, (n, sums, dt) in result.items():
                panels = (
                    1
                    if desc[f][2] == shared
                    or not any("token_rows" in x for x in cfg["runtime"]["tables"]["strategy"])
                    else 2
                )
                write("items", sm, f, n, n * panels, sums, dt)
            assert len(result) == len(v[72])
            continue
        if not d1 and not store:
            continue
        assert len(lease) == len(by[75]) == len(by[79]), (path, sm, len(lease), len(by[79]))
        calls = defaultdict(list)
        for tag in [41, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 59, 61, 62]:
            for t, x, g in v[tag]:
                calls[g].append((t, tag, x))
        steps = {}
        for items in calls.values():
            step = {}
            for t, k, x in sorted(items):
                step[k] = t
                if k == 48:
                    step = {48: t}
                if k == 54:
                    step["tests"] = step.get("tests", 0) + 1
                if k == 53:
                    steps[x - 1] = step.copy()
                    step = {}
        suppliers = {x: g // 4 for t, x, g in v[94]}
        order = sorted(v[75])
        for seq, (ts, f, g) in enumerate(order):
            lid = lease[f]
            phase, moved, exp, pages = desc[f]
            check = checks[lid]
            if store:
                write(
                    "intervals",
                    sm,
                    lid,
                    f,
                    phase,
                    exp,
                    pages,
                    by[95][f],
                    by[79][f],
                    by[43].get(lid, 0),
                    by[58].get(f, 0),
                    by[74][f],
                    ts,
                    check[0],
                    check[1],
                    by[76][f],
                )
            if not seq or not d1:
                continue
            prev = order[seq - 1][1]
            pl = lease[prev]
            start = by[76][prev]
            end = by[79][prev]
            available = f in by[58]
            pub = by[58].get(f, by[95][f])
            claim = by[95][f]
            full = by[74][f]
            # Partition exactly by clamping milestones into the exposed interval.
            x = start
            parts = []
            for u in (end, pub, claim, full, ts):
                y = max(x, min(ts, u))
                parts.append(y - x)
                x = y

            def delta(i, j, x, by=by):
                return max(0, by[j][x] - by[i][x]) if x in by[i] and x in by[j] else 0

            merge = delta(68, 69, prev)
            h = delta(70, 71, prev)
            step = steps.get(f, {})

            # Attribute a successor service only if the two markers
            # belong to this successful expansion.
            for label, left, right in [
                ("inbox", step.get(48), step.get(49)),
                ("select", step.get(50), step.get(51)),
                ("issue", step.get(41), step.get(43)),
                ("expand", step.get(52), step.get(53)),
                ("prime", by[61].get(f), by[62].get(f)),
                ("publish", by[62].get(f), pub),
                ("chain_pickup", pub, claim),
                ("feed_pickup", by[57].get(f), by[94].get(f)),
                ("full", claim, full),
            ]:
                if left is None or right is None or right < left:
                    continue
                value = overlap[label]
                value[0] += 1
                value[1] += max(0, min(right, start) - left)
                value[2] += right - left

            def sub(i, j, step=step):
                return max(0, step[j] - step[i]) if i in step and j in step else 0

            write(
                "transitions",
                sm,
                seq,
                int(available),
                g // 4,
                phase,
                moved,
                int(bool(check[1])),
                int(ts <= start),
                max(ts - start, 0),
                *parts,
                merge,
                max(0, by[73][prev] - start - merge - h),
                h,
                delta(72, 79, prev),
                delta(44, 45, pl) if by[47].get(pl, 0) < pub else 0,
                delta(45, 46, pl) if by[47].get(pl, 0) < pub else 0,
                delta(46, 47, pl) if by[47].get(pl, 0) < pub else 0,
                sub(48, 49),
                sub(50, 51),
                sub(54, 55),
                sub(41, 43),
                sub(52, 53),
                delta(61, 62, f),
                max(0, pub - by[62].get(f, pub)),
                delta(57, 94, f),
                max(0, start - pub),
                max(0, min(start, pub) - step.get(48, step.get(52, pub))),
                suppliers.get(f, -1),
                step.get("tests", 0),
                *services.get((sm, f), (0, 0)),
            )
    for label, stats in overlap.items():
        write("step_overlap", label, *stats)
    if store:
        for id, stats in sorted(checks.items()):
            write("checks", id, *stats)
    if d8:
        with gzip.open(log) as f:
            plan = json.load(f)
        base = min(x["bootstrap_ns"] for x in plan["forecasts"])
        ran = defaultdict(list)
        for x in plan["leases"]:
            ran[x["executor"]].append(x)
        for r in plan["migrations"]:
            lease = plan["leases"][r["id"]]
            # At capacity one the highest-key earlier service must release
            # the only frame. Hold all other assignments and durations fixed.
            prev = max(
                (x for x in ran[r["source"]] if x["id"] < lease["id"]),
                key=lambda x: x["end_ns"],
                default=None,
            )
            bound = max(r["transfer_ns"], prev["end_ns"] if prev else 0)
            if lease["projection"]:
                origin = (
                    sum(e >= 0 for ids in plan["ids"] for e in ids)
                    if lease["expert"] == shared
                    else lease["offset"] - lease["block"] * lease["width"]
                )
                bound = max(
                    bound,
                    max(
                        plan["hidden_ns"][origin + (u % lease["blocks"]) * lease["width"]]
                        for u in range(lease["begin"], lease["end"])
                    ),
                )
            write(
                "moves",
                r["id"],
                r["source"],
                r["destination"],
                r["transfer_ns"] - base,
                lease["issue_ns"] - base,
                r["late_ns"] - base,
                r["late_ns"] - lease["issue_ns"],
                prev["id"] if prev else -1,
                bound - base,
                bound - lease["issue_ns"],
            )
    for f, _ in files.values():
        f.close()
    (work / "done").touch()


if __name__ == "__main__":
    paths = [
        p
        for k in ("timeline", "D3", "mixed")
        for p in (data / k).glob("*.json")
        if "release" not in p.name
    ]
    with ProcessPoolExecutor(10) as pool:
        for path, _result in zip(paths, pool.map(process, paths), strict=True):
            print(path, flush=True)
