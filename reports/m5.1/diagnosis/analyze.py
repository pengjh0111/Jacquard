"""Regenerate one diagnosis from its shipped samples using Python and NumPy."""

import csv
import json
import lzma
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean as geo
from statistics import mean
from statistics import median as med
from xml.sax.saxutils import escape

import numpy as np

base = Path(__file__).resolve().parent


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def raw(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def write(p, rows):
    rows = list(rows)
    with p.open("w") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()})


def groups(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    return sorted(g.items())


def percent(v):
    return tuple(float(x) for x in np.percentile(v, [10, 50, 90]))


def show(x):
    if x is None:
        return "—"
    if isinstance(x, (float, np.floating)):
        return f"{x:.3f}"
    return str(x)


def table(header, values):
    def line(row):
        return "| " + " | ".join(map(show, row)) + " |"

    return "\n".join([line(header), line(["---"] * len(header)), *map(line, values)])


def chart(folder, title, rows):
    height = 90 + len(rows) * 28
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="810" height="{height}" '
        f'viewBox="0 0 810 {height}"><rect width="100%" height="100%" '
        'fill="#f7fafc"/><g font-family="sans-serif" fill="#152d45"><text x="22" '
        f'y="32" font-size="18" font-weight="bold">{escape(title)}</text>'
    ]
    scale = 458 / max(abs(v) for k, v in rows)
    for i, (k, v) in enumerate(rows):
        y = 60 + i * 28
        length = abs(v) * scale
        color = "#0a7679" if v >= 0 else "#ba502d"
        svg.append(
            f'<text x="22" y="{y + 13}" font-size="14">{escape(str(k))}</text><rect '
            f'x="220" y="{y}" width="{length:.2f}" height="16" rx="2" fill="{color}"/>'
            f'<text x="{230 + length:.2f}" y="{y + 13}" font-size="14">{v:.3f}</text>'
        )
    (folder / "summary.svg").write_text("\n".join(svg + ["</g></svg>"]) + "\n")


def result(d, title, setup, tbl, observation, axis, values, extra=""):
    chart(d, axis, values)
    text = f"## {d.name} · {title}\n\n{setup}\n\n{tbl}\n\n{observation}\n\n{extra}".strip()
    (d / "summary.md").write_text(text + f"\n\n![{axis}](summary.svg)\n")
    print(text)


def graph(d):
    for t in raw(d / "trials.jsonl"):
        if "runs" not in t:
            continue
        j = t["runs"][-1]
        x = dict(
            w=t["w"],
            route=t["route"],
            b=t["b"],
            case=t["case"],
            control_us=j["A"][1],
            p10=j["B"][0],
            median_us=j["B"][1],
            p90=j["B"][2],
            speed=j["A"][1] / j["B"][1],
            attempts=len(t["runs"]),
            drift=j["drift"],
            layers=t["layers"],
            bitwise=t["bitwise"],
            max_error=t["max_error"],
            tail=t["stamps"][5],
        )
        if "idle" in t:
            for k in ("idle", "combine", "w2_idle", "w2_us", "leases", "bytes", "page_ns", "pages"):
                x[k] = t[k]
            x["trace_gap_ns"] = t["gap"][1]
        if s := t.get("timed"):
            x.update(
                exposed_ns=s["pct"][1],
                overlap=s["overlap"],
                timing_overhead=s["timing"] / s["control"] - 1,
            )
        yield x


def micro(d, n):
    samples = raw(d / (n + ".jsonl"))[2:]
    return [dict(**{k: v for k, v in r.items() if k != "ns"}, **r["ns"]) for r in samples]


def compressed(d, name):
    parts = sorted(d.glob(name + ".csv.xz*"))
    content = lzma.decompress(b"".join(x.read_bytes() for x in parts))
    if "JQ_CSV" in os.environ:
        p = Path(os.environ["JQ_CSV"]) / d.name
        p.mkdir(exist_ok=True, parents=True)
        (p / (name + ".csv")).write_bytes(content)
    return content.decode().splitlines()


def point(r):
    return r["w"], r["route"], r["b"]


def d1(d):
    lines = compressed(d, "transitions")
    names = lines[0].split(",")[4:]
    # Use an integer matrix so that all 64-bit clock differences remain exact.
    buf = defaultdict(list)
    for line in lines[1:]:
        w, r, b, case, vs = line.split(",", 4)
        buf[w, r, int(b), case].append(vs)
    segments = []
    detail = []
    allrows = {}

    def index(x):
        return names.index(x)

    for key, vs in buf.items():
        x = np.fromstring(",".join(vs), dtype=np.int64, sep=",").reshape(-1, len(names))
        allrows[key] = x
        assert np.all(x[:, index("ns")] == x[:, index("tail") : index("residual") + 1].sum(1))
    for name in ["default", "auto", "compute", "stream", "small"]:
        for b in [1, 64, 1024]:
            subset = [x for (w, r, t, c), x in allrows.items() if t == b and c == name]
            a = np.concatenate(subset)
            v = a[a[:, index("pub_observed")] == 1]
            for label, mask in [
                ("all", np.ones(len(v), dtype=bool)),
                ("first", v[:, 1] == 1),
                ("later", v[:, 1] > 1),
            ] + [
                (f"{p}-{m}-{q}", (v[:, 4] == p) & (v[:, 5] == m) & (v[:, 6] == q))
                for p in [0, 1]
                for m in [0, 1]
                for q in [0, 1]
            ]:
                rows = v[mask]
                if not len(rows):
                    continue
                q = dict(
                    layout=name,
                    b=b,
                    group=label,
                    count=len(rows),
                    overlap=float(rows[:, index("overlap")].mean()),
                )
                for k in names[index("ns") :]:
                    vals = rows[:, index(k)]
                    for quant, t in zip(["p10", "p50", "p90"], percent(vals), strict=True):
                        q[k + "_" + quant] = t
                    q[k + "_mean"] = float(vals.mean())
                detail.append(q)
            ns = v[:, index("ns")].sum()
            segments.append(
                [
                    name,
                    b,
                    len(a),
                    np.median(a[:, index("ns")]) / 1000,
                    100 * np.mean(a[:, index("overlap")]),
                    *[
                        100 * v[:, index(k)].sum() / ns
                        for k in ("tail", "control", "pickup", "first")
                    ],
                ]
            )
    write(d / "distribution.csv", detail)
    menus = []
    for (w, r, b, c), x in allrows.items():
        if w != "W1" or c not in ("default", "small"):
            continue
        row = dict(route=r, b=b, layout=c)
        for k in ["ns", "tail", "control", "pickup", "first"]:
            row[k] = float(np.median(x[:, index(k)]))
        menus.append(row)
    write(d / "menus.csv", menus)
    overhead_groups = []
    for (w, r, b, c), x in allrows.items():
        v = x[x[:, 2] == 1]
        row = dict(w=w, route=r, b=b, layout=c, count=len(v))
        for k in ("candidates", "ahead_ns", "covered_ns", "ctrl_ns", "retire_ns", "feed_pickup"):
            vals = v[:, index(k)]
            row[k + "_mean"] = float(vals.mean())
            row[k + "_nonzero"] = int((vals > 0).sum())
        overhead_groups.append(row)
    write(d / "overlap.csv", overhead_groups)
    values = raw(d / "operations.jsonl")[2:]
    ops = []
    for op, label, step, counts in [
        (
            0,
            "ld.acquire.gpu",
            "dependency, inbox",
            "1 / dependency block checked, 1 / tail check",
        ),
        (1, "atom.cas.acq_rel.gpu", "32-bit comparison probe", "one per iteration"),
        (2, "red.add.relaxed.gpu", "notify", "1 / retired lease"),
        (3, "fence.acq_rel.gpu", "notify", "1 / retired lease"),
        (4, "red then fence", "ordered repetition", "one pair"),
    ]:
        row = dict(op=label, step=step, count=counts)
        for j in values:
            if j["op"] == op:
                for k, t in zip(["p10", "p50", "p90"], percent(j["first"]), strict=True):
                    row[("stream_" if j["load"] else "idle_") + k] = t
        ops.append(row)
    for op, label, step in [
        (0, "ld.acquire.gpu.u64", "lease transition"),
        (1, "atom.cas.acq_rel.gpu.u64", "lease transition"),
        (4, "fence then red", "notify"),
    ]:
        row = dict(op=label, step=step, count="1 / transition" if op < 4 else "one pair")
        for j in raw(d / "lease64.jsonl")[2:]:
            if j["op"] == op:
                for k, t in zip(["p10", "p50", "p90"], percent(j["first"]), strict=True):
                    row[("stream_" if j["load"] else "idle_") + k] = t
        ops.append(row)
    ops.extend(
        [
            dict(
                op="st.relaxed.gpu",
                step="progress",
                count="5 stores per publish, 2 publishes per lease",
            ),
            dict(
                op="ld.relaxed + ordinary ld + st.release",
                step="receive",
                count="1 head load per attempt, 1 payload load and 1 head store on success",
            ),
            dict(
                op="global table reads",
                step="decode and prime",
                count="variant per decode, feed/mode per dispatch, shape-specific TMA descriptors",
            ),
        ]
    )
    write(d / "global_ops.csv", ops)
    hist = raw(d / "captures.jsonl")
    overhead = []
    for r in hist + raw(d / "mixed.jsonl"):
        for k in ["timestamps", "trace", "log", "timing"]:
            if k in r:
                overhead.append(
                    dict(
                        w=r["w"],
                        route=r["route"],
                        b=r["b"],
                        layout=r["case"],
                        instrument=(
                            r["kind"]
                            if k == "timing" and r["kind"] in ("repeat", "directtime")
                            else k
                        ),
                        plain_us=r["single"],
                        observed_us=r[k],
                        delta_us=r[k] - r["single"],
                        ratio=r[k] / r["single"],
                    )
                )
    write(d / "overhead.csv", overhead)
    write(
        d / "boundaries.csv",
        [
            dict(
                w=w,
                route=r,
                b=b,
                layout=c,
                count=len(x),
                missing_pub=int((x[:, 2] == 0).sum()),
                ns=med(x[:, index("ns")].tolist()),
                prepublished=float((x[:, index("ahead_ns")] > 0).mean()),
            )
            for (w, r, b, c), x in allrows.items()
        ],
    )
    pick = [
        (x["layout"] + " " + str(x["b"]), x["ns_p50"] / 1000)
        for x in detail
        if x["group"] == "all" and x["layout"] in ("default", "auto")
    ]
    result(
        d,
        "Fragment boundaries",
        "Order chains by first MMA issue per CTA. Clamp finish, chain publish, "
        "selection and first full to the exposed interval. All zero gaps count. "
        "Percentages use pooled time and omit boundaries without a publication "
        "clock.",
        table(
            [
                "layout",
                "B",
                "edges",
                "p50 µs",
                "overlap %",
                "tail %",
                "control %",
                "pickup %",
                "full %",
            ],
            segments,
        ),
        "The control interval includes blocked scans and scheduling gaps. "
        "Substeps in distribution.csv are inclusive service intervals and can "
        "overlap. The group code orders phase, migrated and previously blocked "
        "flags. A feed becomes eligible only after chain pickup. The first full "
        "interval includes delay waiting for the supplier. The residual from "
        "full to first MMA is retained.",
        "Exposed switch median (µs)",
        pick,
        table(
            ["global operation", "idle ns", "stream ns"],
            [[x["op"], x["idle_p50"], x["stream_p50"]] for x in ops[:8]],
        ),
    )


def d2(d):
    ref = {(r["workload"], r["route"], int(r["b"])): r for r in read(d / "reference.csv")}
    rows = list(graph(d))
    assert len(rows) == 480
    best = []
    for k, g in groups(rows, point):
        j = min(g, key=lambda r: r["median_us"])
        r = ref[k]
        best.append(
            dict(
                **j,
                backend=r["best"],
                best_us=r["best_us"],
                weight_us=r["weight_us"],
                vs_best=float(r["best_us"]) / j["median_us"],
                over_floor=j["median_us"] / float(r["weight_us"]),
            )
        )
    write(d / "best.csv", best)
    write(d / "ablation.csv", rows)
    perf = []
    for n, g in groups(rows, lambda r: r["case"]):
        perf.append(
            [
                n,
                geo(r["speed"] for r in g),
                med(r["exposed_ns"] for r in g) / 1000,
                mean(r["idle"] for r in g) * 100,
                mean(r["combine"] for r in g) * 100,
            ]
        )
    contrasts = []
    for (w, route, b), g in groups(rows, point):
        q = {r["case"]: r for r in g}
        for a, z in [
            ("L2-2", "L4-1"),
            ("L6-2", "L0-1"),
            ("L6-32", "L0-1"),
            ("L1-8", "L0-1"),
            ("L1-32", "L0-1"),
            ("L3-1", "L2-2"),
            ("L3-8", "L2-2"),
            ("L3-32", "L2-2"),
        ]:
            contrasts.append(
                dict(
                    w=w,
                    route=route,
                    b=b,
                    case=a,
                    ref=z,
                    relative_speed=q[a]["speed"] / q[z]["speed"],
                    gap_change_ns=q[a]["exposed_ns"] - q[z]["exposed_ns"],
                )
            )
    write(d / "contrasts.csv", contrasts)
    result(
        d,
        "Frames and lookahead",
        "Use 48 points per admitted layout. Compare paired medians with L0. The "
        "suffix gives the pending lease lookahead. L4 is the one-frame chooser "
        "result with three groups. L5 failed final assembly admission.",
        table(["layout", "speedup", "p50 gap µs", "idle %", "combine %"], perf),
        f"The per-point winner reaches {geo(x['vs_best'] for x in best):.3f}× the "
        f"E1 graph baseline and takes {geo(x['over_floor'] for x in best):.3f}× "
        "the weight lower bound. The per-point minimum has selection bias. L6 "
        "uses PageK=64, two self-supplied frames and a uniform register cap. The "
        "L5 versus L2 tile contrast is unavailable.",
        "Speedup vs L0 (geometric mean)",
        [(r[0], r[1]) for r in perf],
    )


def d3(d):
    trials = raw(d / "trials.jsonl")
    controls = {point(t): t for t in trials if t["case"] == "default"}
    rows = list(graph(d))
    for r in rows:
        ref = controls[point(r)]
        r.update(before_w2_idle=ref["w2_idle"], before_w2_us=ref["w2_us"])
    write(d / "release.csv", rows)
    vals = micro(d, "combine")
    write(d / "micro.csv", vals)
    by = defaultdict(list)
    for line in compressed(d, "items")[1:]:
        w, route, b, n, x = line.split(",", 4)
        by[n, int(b)].append(x)
    fit = []
    for (name, b), vs in sorted(by.items()):
        z = np.fromstring(",".join(vs), sep=",").reshape(-1, 6)
        x = z[:, 2]
        y = z[:, 5]
        a = np.column_stack([np.ones(len(x)), x])
        c, m = np.linalg.lstsq(a, y, rcond=None)[0]
        r2 = 1 - ((y - c - m * x) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        fit.append(
            dict(
                layout=name,
                b=b,
                items=len(y),
                min_tokens=x.min(),
                max_tokens=x.max(),
                intercept_ns=c if np.ptp(x) else None,
                token_ns=m if np.ptp(x) else None,
                r2=r2 if np.ptp(x) else None,
                median_ns=float(np.median(y)),
                atoms=int(z[:, 3].sum()),
                sums=int(z[:, 4].sum()),
            )
        )
    write(d / "model.csv", fit)
    perf = [
        [
            b,
            geo(r["speed"] for r in g),
            mean(r["before_w2_idle"] for r in g),
            mean(r["w2_idle"] for r in g),
            geo(r["before_w2_us"] / r["w2_us"] for r in g),
        ]
        for b, g in groups(rows, lambda r: r["b"])
    ]
    result(
        d,
        "Combine and frame lifetime",
        "P3 snapshots the token list location and live extent before finishing. "
        "All 48 production comparisons require bitwise equality. The phase trace "
        "includes whole executor records ending after the first down chain "
        "starts. Idle is executor-weighted.",
        table(["B", "speedup", "idle before", "idle after", "w2 speedup"], perf),
        "One counter arrival per live token and panel follows from unique top-k "
        "IDs. The measured return value counts sums. When every item has one "
        "token the slope is unidentified. The microbenchmark isolates arrival "
        "from sum and uses the W1 hidden dimension and top k.",
        "64-token item time (µs)",
        [
            (name, next(x["median"] for x in vals if x["mode"] == i and x["n"] == 64) / 1000)
            for i, name in enumerate(
                ["serial", "parallel", "block", "row counter", "tile sum", "row sum"]
            )
        ],
        table(
            ["layout", "B", "intercept ns", "ns/token", "R²"],
            [[r[k] for k in ("layout", "b", "intercept_ns", "token_ns", "r2")] for r in fit],
        ),
    )


def d4(d):
    vals = raw(d / "bootstrap.jsonl")[2:]
    steps = "load scan1 goal scan2 cuts scan3 loads loop1 scan4 loop2 scan5 close total"
    records = [
        dict(
            grid=r["grid"],
            experts=r["e"],
            skew=r["skew"],
            workers=r["w"],
            hot=r["hot"],
            **dict(
                zip(
                    steps.split(),
                    r["steps"],
                    strict=True,
                )
            ),
            **r["ns"],
        )
        for r in vals
    ]
    write(d / "bootstrap.csv", records)
    pack = micro(d, "pack")
    write(d / "pack.csv", pack)
    rows = []
    for (w, b), g in groups(read(d / "opening_cta.csv"), lambda r: (r["w"], int(r["b"]))):
        valid = [r for r in g if int(r["page"]) > 0]

        def us(a, b=None, valid=valid):
            return med(int(r[a]) - (int(r[b]) if b else 0) for r in valid) / 1000

        stats = Counter(r["result"] for r in g)
        rows.append(
            [
                w,
                b,
                len(valid),
                us("boot"),
                us("pack"),
                us("page", "launch"),
                us("page", "counts"),
                stats["success"],
                stats["dependency"],
            ]
        )
    perf = [
        [
            n,
            *[med(r["total"] for r in g if r["hot"] == i) / 1000 for i in (0, 1)],
            mean((r["loop1"] + r["loop2"]) / r["total"] for r in g),
        ]
        for n, g in groups(records, lambda r: r["workers"])
    ]
    stages = []
    for (w, b), g in groups(read(d / "opening_cta.csv"), lambda r: (r["w"], int(r["b"]))):
        for start, end in [
            ("counts", "page"),
            ("launch", "first_test"),
            ("first_test", "cas"),
            ("cas", "page"),
            ("packed_ready", "page"),
            ("launch", "first_ctrl"),
        ]:
            values = [
                int(x[end]) - int(x[start])
                for x in g
                if int(x[end]) and int(x[start]) and int(x[end]) >= int(x[start])
            ]
            if not values:
                continue
            stages.append(
                dict(
                    w=w,
                    b=b,
                    start=start,
                    end=end,
                    n=len(values),
                    **dict(zip(["p10", "p50", "p90"], percent(values), strict=True)),
                )
            )
    write(d / "intervals.csv", stages)
    result(
        d,
        "Opening",
        "The first two launches of the isolated probe are warmups. Each measured "
        "launch makes two calls. W varies independently of grid occupancy. Every "
        "production CTA reports its own clock offsets in ns.",
        table(["workers", "first µs", "repeat µs", "loop share"], perf),
        "Loop 2 includes residual capacity arithmetic. Load includes the initial "
        "pricing pass. Blank work has no routed timestamp and is excluded from "
        "the medians. For shared experts a successful direct launch can be "
        "static. Packing publication batches one contiguous expert range.",
        "First build time by W (µs)",
        [(str(x[0]), x[1]) for x in perf],
        table(
            [
                "layer",
                "B",
                "routed CTAs",
                "boot µs",
                "pack µs",
                "launch to page µs",
                "counts to page µs",
                "direct OK",
                "blocked",
            ],
            rows,
        ),
    )


def d5(d):
    ops = raw(d / "icache.jsonl")[2:]
    times = [
        dict(
            kib=r["kib"],
            stream=r["load"],
            first_ns=med(r["first"]),
            repeat_ns=med(r["second"]),
            ns_per_kib=r["delta"]["median"] / r["kib"],
            **r["delta"],
        )
        for r in ops
    ]
    write(d / "icache.csv", times)
    calls = read(d / "bootstrap_calls.csv")
    size = read(d / "sizes.csv")
    comp = []
    for name in ["default", "small"]:
        s = "prod" if name == "default" else "P5"
        for mode in ["internal", "external"]:
            size0 = next(
                int(r["bytes"])
                for r in size
                if r["w"] == "W1"
                and r["type"] == "text"
                and r["routing"] == mode
                and r["build"] == s
            )
            c = [
                r
                for r in read(d / "controller.csv")
                if r["w"] == "W1"
                and r["layout"] == name
                and (r["route"] == "natural") == (mode == "internal")
            ]
            for b, g in groups(c, lambda r: int(r["b"])):
                opening = [
                    r
                    for r in read(d / "opening.csv")
                    if r["layout"] == name
                    and int(r["b"]) == b
                    and (r["route"] == "natural") == (mode == "internal")
                    and int(r["page"])
                ]
                boot = [
                    r
                    for r in calls
                    if int(r["b"]) == b and (r["route"] == "natural") == (mode == "internal")
                ]
                comp.append(
                    dict(
                        layout=name,
                        mode=mode,
                        b=b,
                        text=size0,
                        boot=med(int(r["boot"]) for r in opening),
                        page=med(int(r["page"]) - int(r["counts"]) for r in opening),
                        decision=med(
                            int(r["candidates"]) + int(r["transfers"]) + int(r["mail"]) for r in g
                        ),
                        round=med(int(r["total"]) for r in g),
                        repeat_delta=med(int(r["cold"]) - int(r["hot"]) for r in boot),
                    )
                )
    p13 = []
    for w in [4, 16, 64, 128, 256]:
        r = raw(d / f"control{w}.jsonl")[-1]
        s = [
            int(x["bytes"])
            for x in size
            if x["w"] == "p13" and x["type"] == "text" and f"roundTripILj{w}E" in x["symbol"]
        ]
        p13.append([w, med(r["round"]) / 1000, sum(s)])
    for j in comp:
        entry = next(
            r
            for r in read(d.parent / "D1/menus.csv")
            if (r["route"] == "natural") == (j["mode"] == "internal")
            and int(r["b"]) == j["b"]
            and r["layout"] == j["layout"]
        )
        j.update({"switch_" + k: entry[k] for k in ("ns", "tail", "control", "pickup", "first")})
    write(d / "compare.csv", comp)
    result(
        d,
        "Code footprint and repeated execution",
        "W1 small retains only the active token 128 visitor. The instruction "
        "probe repeats a dependent IMAD sequence in the same launch. Requested "
        "KiB exclude function entry and return. Static line counts use the "
        "innermost line table location.",
        table(
            [
                "menu",
                "routing",
                "B",
                "bytes",
                "boot ns",
                "counts to page ns",
                "round ns",
                "boot Δ ns",
            ],
            [
                [
                    r[k]
                    for k in [
                        "layout",
                        "mode",
                        "b",
                        "text",
                        "boot",
                        "page",
                        "round",
                        "repeat_delta",
                    ]
                ]
                for r in comp
            ],
        ),
        "The bootstrap repeat is a separate full-menu run. It reuses data and "
        "instructions. Neither the repeat delta nor the straight-line probe "
        "isolates a production instruction miss rate. Probe rounds have "
        "synthetic progress and a separate transfer workload.",
        "First minus repeat (ns/KiB)",
        [
            (str(r["kib"]) + (" KiB, stream" if r["stream"] else " KiB, idle"), r["ns_per_kib"])
            for r in times
        ],
        table(["isolated W", "p13 round µs", "entry bytes"], p13),
    )


def d6(d):
    runs = list(graph(d))
    controls = {point(r): r for r in raw(d.parent / "D1/captures.jsonl") if r["case"] == "default"}
    for r in runs:
        r["before_w2_us"] = controls[point(r)]["w2_us"]
        r["w2_ratio"] = r["before_w2_us"] / r["w2_us"]
        r["pages_requested"] = int(r["case"][3:]) if r["case"] != "pre-1" else "all"
    write(d / "prefetch.csv", runs)
    replay = raw(d / "replay/trials.jsonl")
    write(d / "replay/validation.csv", replay)
    gaps = read(d / "idle.csv")
    by = defaultdict(list)
    for line in compressed(d, "kspan")[1:]:
        w, route, b, c, vals = line.split(",", 4)
        by[w, route, b, c].append(vals)
    quantities = []
    for key, v in by.items():
        w, route, b, c = key
        spans = np.fromstring(",".join(v), sep=",", dtype=np.int64).reshape(-1, 9)
        idle = [
            int(r["gap"])
            for r in gaps
            if (r["w"], r["route"], r["b"], r["layout"]) == key and int(r["up"]) and int(r["down"])
        ]
        q = dict(
            w=w,
            route=route,
            b=b,
            layout=c,
            leases=len(spans),
            subset=int((spans[:, 3] < spans[:, 4]).sum()),
            workers=len(idle),
        )
        for k, x in [
            ("ready_minus_completion", spans[:, -2]),
            ("release_bound", spans[:, -1]),
            ("worker_gap", idle),
        ]:
            if len(x):
                q.update(
                    {k + t: v for t, v in zip(("_p10", "_p50", "_p90"), percent(x), strict=True)}
                )
        quantities.append(q)
    write(d / "dependency.csv", quantities)
    done = {}
    for x in csv.DictReader(compressed(d, "expert_timeline")):
        key = tuple(x[k] for k in ["w", "route", "b", "layout", "expert"])
        done[key] = max(done.get(key, -(2**63)), int(x["h_plan"]))
    write(
        d / "experts.csv",
        [
            dict(w=w, route=r, b=b, layout=layout, expert=e, h_ns=t)
            for (w, r, b, layout, e), t in sorted(done.items())
        ],
    )
    stats = []
    for (layout, b), g in groups(replay, lambda r: (r["layout"], r["b"])):
        valid = [r for r in g if r["eligible"]]
        stats.append(
            [
                layout,
                b,
                len(valid),
                len(g),
                med(abs(x["error"]) for x in g) * 100,
                *[
                    med(x["model_ns"] - x[n + "_ns"] for x in valid) / 1000
                    for n in ["k", "striped", "both"]
                ],
            ]
        )
    result(
        d,
        "Phase dependency replay",
        "Replay uses measured fragment service and frame availability, frozen "
        "executors, observed launch offsets and median transition cost by phase "
        "and lease boundary. Striping distributes sorted up leases cyclically. "
        "The graph retains the actual row cuts. A positive delta means an "
        "earlier finish.",
        table(["layout", "B", "used", "total", "MdAPE %", "K µs", "stripe µs", "both µs"], stats),
        "Validation compares against last observed fragment finish in the "
        "instrumented invocation. A 15% absolute error screen excludes poorly "
        "reproduced points. Service is held fixed, including contention. "
        "Migration, mode order, transfer costs and new cache effects are not "
        "recomputed. Plan and timing clocks have separate origins. The "
        "retirement bound is conservative. Grouped publications can overestimate "
        "a subrange dependency.",
        "Median signed gain from K-span release (µs)",
        [(f"{x[0]} {x[1]}", x[5]) for x in stats],
        table(
            ["prefetch pages", "paired speedup", "w2 median µs", "w2 ratio"],
            [
                [
                    k,
                    geo(x["speed"] for x in g),
                    med(x["w2_us"] for x in g),
                    geo(x["w2_ratio"] for x in g),
                ]
                for k, g in groups(runs, lambda r: str(r["pages_requested"]))
            ],
        ),
    )


def d7(d):
    trials = raw(d / "sources.jsonl")[2:]
    rows = []
    for t in trials:
        p10, ns, p90 = percent(t["page_ns"])
        rows.append(
            dict(
                **{k: v for k, v in t.items() if k not in ["page_ns", "local"]},
                p10=p10,
                p50=ns,
                p90=p90,
                local_ns=t["local"]["median"],
                rate=t["bytes"] / ns,
            )
        )
    write(d / "source.csv", rows)
    write(
        d / "concurrency.csv",
        [x for x in rows if x["source"] == 0 and x["mma"] and x["act"] and x["depth"] == 2],
    )
    prod = list(graph(d))
    write(d / "depth.csv", prod)

    def pick(sm, depth, src, act, mma):
        return next(
            r["rate"]
            for r in rows
            if (r["sm"], r["depth"], r["source"], r["act"], r["mma"], r["rival"])
            == (sm, depth, src, act, mma, 0)
        )

    perf = []
    for sm, g in groups(rows, lambda r: r["sm"]):
        cold = max(x["rate"] for x in g if not x["act"] and not x["mma"])
        ok = [
            (r["depth"], r["source"])
            for r in g
            if not r["rival"] and r["act"] and r["mma"] and r["rate"] >= 0.95 * cold
        ]
        perf.append(
            [sm, cold, *[pick(sm, d, 0, 1, 1) for d in (2, 3, 4)], min(ok) if ok else "unreached"]
        )
    contrast = [
        [
            src,
            *[pick(perf[-1][0], 2, src, a, m) for a, m in [(0, 0), (1, 0), (0, 1), (1, 1)]],
            pick(perf[-1][0], 4, src, 1, 1),
        ]
        for src in range(4)
    ]
    result(
        d,
        "Page source and concurrency",
        "Report weight bytes per ns per SM over the grid makespan, with 128 "
        "pages per chain and 15 repetitions. The cold reference is the fastest "
        "matched pure stream without activation at each active count. Each page "
        "carries 32 KiB of weights.",
        table(["SMs", "cold", "D2", "D3", "D4", "first 95% (D,source)"], perf),
        "Sources 0 to 3 are a 64-row box, a packed 32 KiB transfer, four packed "
        "8 KiB transfers and a 128-row box. Pure streams can use D=1. Pipe "
        "requires D>1 and keeps one MMA group outstanding. Dense D=5 or 6 "
        "exceeds opt-in SMEM. The D4 production build fits external routing "
        "only. The atomic rival uses a single active lane in its warp.",
        "Production page source at D=4 (B/ns/SM)",
        [(str(x[0]) + " SMs", x[4]) for x in perf],
        table(["source", "pure", "+act", "+MMA", "both", "both D4"], contrast),
    )


def d8(d):
    rounds = read(d / "rounds.csv")
    exits = read(d / "exit.csv")
    moves = read(d / "moves.csv")
    perf = []
    for k, g in groups(rounds, point):
        m = [int(r["early"]) / 1000 for r in moves if point(r) == k]
        e = next(r for r in exits if point(r) == k)
        perf.append(
            [
                *k,
                len(g),
                *[
                    mean(int(r[y]) for r in g) / 1000
                    for y in ["samples", "candidates", "transfers", "mail", "sleep", "total"]
                ],
                (int(e["exit"]) - int(e["notify"])) / 1000,
                len(m),
                med(m) if m else None,
            ]
        )
    write(
        d / "benefit.csv",
        [
            dict(
                w=w,
                route=r,
                b=b,
                n=len(g),
                estimated_sum_ns=sum(int(x["early"]) for x in g),
                forecast_sum_ns=sum(int(x["forecast_gain"]) for x in g),
                **dict(
                    zip(
                        ["p10", "median", "p90"], percent([int(x["early"]) for x in g]), strict=True
                    )
                ),
            )
            for (w, r, b), g in groups(moves, point)
        ],
    )
    result(
        d,
        "Controller and termination",
        "All rows are timing-build intervals except transfer estimates, which "
        "use independent plan launches. Report µs per round including repeated "
        "candidate reductions. The final sample that discovers completion has no "
        "decision.",
        table(
            [
                "w",
                "route",
                "B",
                "rounds",
                "update",
                "candidate",
                "choose",
                "mail",
                "sleep",
                "total",
                "exit lag",
                "moves",
                "gain",
            ],
            perf,
        ),
        "Choose is the decision remainder including synchronization. Mail "
        "brackets successful inbox publication. The source estimate uses the "
        "latest predecessor completion on the source, the transfer time and the "
        "hidden dependency. The separate forecast includes the entire remaining "
        "queue. Positive gain means earlier issue at the final destination. It "
        "cannot establish causal net speedup. A small negative lag is possible "
        "because notify is timed after publication.",
        "Mean controller round (µs)",
        [(" ".join(x[:3]), x[9]) for x in perf],
    )


def d9(d):
    rows = []
    for r in raw(d / "trials.jsonl"):
        a = dict(w=r["w"], b=r["b"], case=r["case"])
        if "error" in r:
            a["rejection"] = r["error"]
        else:
            t = r["stamps"]
            a.update(
                logits=t[2] - t[1],
                counts=t[3] - t[1],
                max_body=r["body_max"],
                single_us=r["single_us"],
                time_us=r["time_us"],
                **dict(
                    zip(
                        ["body", "logits_barrier", "reduction", "topk_append", "select_barrier"],
                        r["parts"],
                        strict=True,
                    )
                ),
            )
        rows.append(a)
    write(d / "router.csv", rows)
    perf = []
    for (w, b), g in groups([r for r in rows if "counts" in r], lambda x: (x["w"], x["b"])):
        win = min(g, key=lambda x: x["counts"])
        early = min(g, key=lambda x: x["logits"])
        perf.append(
            [
                w,
                b,
                early["case"],
                early["logits"] / 1000,
                win["case"],
                win["counts"] / 1000,
                win["reduction"] / 1000,
                win["topk_append"] / 1000,
            ]
        )
    result(
        d,
        "Internal router",
        "Each point uses the production nine-column buffer. Substeps come from a "
        "separate timing launch. Reduction includes partial loads, conversion "
        "and the partial maximum. Top-k includes normalization, list writes and "
        "publication.",
        table(
            ["layer", "B", "logits winner", "µs", "counts winner", "µs", "reduce µs", "top-k µs"],
            perf,
        ),
        "The verifier caps splits at eight. Each winner minimizes one observed "
        "milestone across eight legal combinations. The body and wait medians "
        "are local and overlapping. They cannot be added to reconstruct the "
        "earliest grid timestamp.",
        "Best counts-ready time (µs)",
        [(str(w) + " " + str(b), c) for w, b, _, _, _, c, *_ in perf],
    )


def d10(d):
    rows = list(graph(d))
    for r in rows:
        n, p, v = r["case"].split("-")
        r.update(layout=n, max_parts=int(p), minimum=int(v))
    write(d / "sweep.csv", rows)
    best = [
        min(g, key=lambda x: x["median_us"])
        for k, g in groups(rows, lambda r: (point(r), r["layout"]))
    ]
    write(d / "best.csv", best)
    perf = []
    for (n, m), g in groups(rows, lambda r: (r["layout"], r["minimum"])):
        perf.append(
            [
                n,
                m,
                geo(x["speed"] for x in g),
                med(x["leases"] for x in g),
                med(x["exposed_ns"] for x in g) / 1000,
                med(x["tail"] for x in g),
                len([x for x in best if x["layout"] == n and x["minimum"] == m]),
            ]
        )
    grid = [
        dict(
            layout=n,
            max_parts=p,
            minimum=m,
            speed=geo(x["speed"] for x in g),
            leases=med(x["leases"] for x in g),
            gap_ns=med(x["exposed_ns"] for x in g),
            tail=med(x["tail"] for x in g),
        )
        for (n, p, m), g in groups(rows, lambda r: (r["layout"], r["max_parts"], r["minimum"]))
    ]
    write(d / "grain.csv", grid)
    result(
        d,
        "Lease granularity",
        "Compare 15 settings per layout and point to the corresponding layout at "
        "the original grain. L6 uses lookahead 2. The scan includes up to four "
        "parts. Each change passes the oracle. Equal cuts with two parts also "
        "require identical bits.",
        table(["layout", "minimum", "speedup", "leases", "gap µs", "tail", "wins"], perf),
        "The table pools maximum part counts. Per-point winners in best.csv "
        "retain both coordinates. The same minimum can produce different "
        "effective cuts with different prices. Small advantages within drift are "
        "inconclusive.",
        "Speedup against own layout",
        [(x[0] + " min " + str(x[1]), x[2]) for x in perf],
    )


def d11(d):
    rows = list(graph(d))
    write(d / "tiles.csv", rows)
    reuse = micro(d, "reuse")
    write(d / "reuse.csv", reuse)
    perf = []
    for (w, b), g in groups(rows, lambda r: (r["w"], r["b"])):

        def value(case, key, g=g):
            return geo(x[key] for x in g if x["case"] == case)

        perf.append(
            [
                w,
                b,
                value("wide", "speed"),
                value("wide", "bytes") / value("default", "bytes"),
                value("default", "page_ns"),
                value("wide", "page_ns"),
                value("share", "speed"),
            ]
        )
    result(
        d,
        "Repeated traversal",
        "The P6 schedule runs the existing weight-sharing handler with N=64 in "
        "each half. The stock pair menu uses N=8. The main comparison uses the "
        "128-token pair and the default 64-token tile. W1 is hot:8.",
        table(
            [
                "w",
                "B",
                "wide speedup",
                "byte ratio",
                "default ns/page",
                "wide ns/page",
                "N8 speedup",
            ],
            perf,
        ),
        "Page times are trace chain durations divided by page counts. Tile "
        "shapes and bytes per page differ. Reuse rates use the per-SM median for "
        "sequential passes on a private MiB. A faster repeat can reflect caching "
        "and cannot establish an L2 hit fraction.",
        "Repeat traversal (B/ns/SM)",
        [
            (str(i), 2**20 / med(x["median"] for x in g))
            for i, g in groups(reuse, lambda r: r["pass"])
        ],
    )


if __name__ == "__main__":
    for n in sys.argv[1:]:
        globals()[n.lower()](base / n)
