"""Join the M4.6 and M5 runs by actual length, workload and distribution."""

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean as gm, median

ROOT = Path.cwd()
OUT = Path(sys.argv[1])
ARCHIVE = OUT.resolve() == Path(__file__).resolve().parent
REFERENCE = "matched" if ARCHIVE else "reference"
LENGTHS = [1, 2, 3, 4, 8, 16, 24, 32, 64, 128, 200, 256, 512, 700, 1024]
ROUTES = ["natural", "uniform", "zipf:1.2", "hot:8"]
DEVICE = json.loads(next(Path("calibration").glob("*.json")).read_text())
GROUPS = DEVICE["groups"]
grid = GROUPS["stream"]["rate"]
# Use the highest measured per-SM throughput at full activity.
rate = (
    max(grid["values"][grid["axes"][2].index(1.0) :: len(grid["axes"][2])])
    * DEVICE["device"]["num_sms"]
)


def load(path):
    return json.loads(path.read_text())


def write(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pct(x):
    return f"{100 * x:.2f}%"


def report(section, lines):
    (OUT / section / "results.md").write_text("\n".join(lines) + "\n")


def grid_rows(path):
    result = {}
    sig = load(path / "env.json")["stamp"]
    assert not sig["dirty"]
    for file in sorted(path.glob("W*.json")):
        doc = load(file)
        assert (
            doc["seed"] == 919 and doc["stamp"]["uuid"] == sig["uuid"] and not doc["stamp"]["dirty"]
        )
        for r in doc["rows"]:
            key = doc["workload"], r["dist"], r["b"]
            assert key not in result
            result[key] = r
    assert len(result) == 300
    return result, sig


def timing():
    base = OUT / "E1"
    old, ref = grid_rows(base / REFERENCE)
    new, run = grid_rows(base / "current")
    assert run["uuid"] == ref["uuid"] and ref["commit"].startswith("0df8dd6")
    assert new.keys() == old.keys()
    rows = []
    for k, r in new.items():
        w, route, b = k
        last = r["attempts"][-1]
        m = last["results"]
        assert r["traffic"]["weight_bytes"] == old[k]["traffic"]["weight_bytes"]
        prev = old[k]["attempts"][-1]["results"]["jq-default"]
        default = m["jq-default"]
        assert default["graph"] and prev["graph"]
        choices = {
            name: x["median"]
            for name, x in m.items()
            if not name.startswith("jq-") and x.get("graph") and x["source"] != "untuned"
        }
        name = min(choices, key=choices.get)
        lower = r["traffic"]["weight_bytes"] / rate / 1000
        t = default["median"]
        rows.append(
            dict(
                w=w,
                route=route,
                b=b,
                m46=prev["median"],
                m5=t,
                p90=default["p90"],
                best=name,
                best_us=choices[name],
                speedup=choices[name] / t,
                sol_us=lower,
                ratio=t / lower,
                drift=bool(last["drift"]),
            )
        )
    write(base / "latency.csv", rows)
    text = [
        "# E1. Graph latency",
        "",
        f"Full-grid calibrated weight rate {rate:.3f} bytes/ns. Same device {run['uuid']}.",
        "",
        "| Workload | Points | Faster than fastest | At most M4.6 | Geometric speedup | Median SoL | Drift on repeat |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for w in sorted({r["w"] for r in rows}):
        group = [r for r in rows if r["w"] == w]
        text.append(
            f"| {w} | {len(group)} | {sum(r['speedup'] > 1 for r in group)} | {sum(r['m5'] <= r['m46'] for r in group)} | {gm(r['speedup'] for r in group):.5f} | {median(r['ratio'] for r in group):.2f} | {sum(r['drift'] for r in group)} |"
        )
    small = [
        r for r in rows if r["w"] == "W1" and r["route"] in ("natural", "zipf:1.2") and r["b"] <= 64
    ]
    text += [
        "",
        f"W1 natural and Zipf through 64 win at {sum(r['speedup'] > 1 for r in small)} of {len(small)} points.",
    ]
    for b in [256, 1024]:
        text += [
            "",
            f"Median latency divided by active weight streaming time through {b} tokens is {median(r['ratio'] for r in rows if r['b'] <= b):.3f}.",
        ]
    text += [
        "",
        "[All measurements and drift flags](latency.csv). Latencies are in microseconds.",
        "",
        "| Shape | Distribution | B | M4.6 | M5 | M5 p90 | Fastest graph | Time | Speedup | SoL |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in rows:
        text.append(
            "| {w} | {route} | {b} | {m46:.2f} | {m5:.2f} | {p90:.2f} | {best} | {best_us:.2f} | {speedup:.5f} | {ratio:.2f} |".format(
                **r
            )
        )
    report("E1", text)
    return {(r["w"], r["route"], r["b"]): r for r in rows}


def traces():
    data = defaultdict(dict)
    for path in sorted((OUT / "E2").glob("W*-*.jsonl")):
        for r in map(json.loads, path.read_text().splitlines()):
            assert not r["stamp"]["dirty"]
            key = r["w"], r["route"], r["b"]
            assert key not in data[r["case"]]
            data[r["case"]][key] = r
    return data


def ablation(data, times):
    rows = []
    ref = {}
    for w in ("W1", "W5"):
        raw = (OUT / "E1" / REFERENCE / f"{w}_trace.jsonl").read_text().splitlines()
        assert not json.loads(raw[0])["stamp"]["dirty"]
        for r in map(json.loads, raw[1:]):
            ref[w, r["dist"], r["b"]] = r
    table = [
        "# E2. Changes in graph latency",
        "",
        "Ratios above one favor the second setting. A0 uses the matched M4.6 run.",
        "",
        "| Workload | Change | Points | Geometric ratio | Faster points |",
        "|---|---|---:|---:|---:|",
    ]
    for w in ("W1", "W5"):
        cases = defaultdict(dict)
        keys = [k for k in data["A1"] if k[0] == w]
        assert len(keys) == 18
        for key in keys:
            _, route, b = key
            r = ref[key]
            orig = times[key]["m46"]
            cases["A0"][key] = orig
            rows.append(
                dict(
                    w=w,
                    route=route,
                    b=b,
                    case="A0",
                    median_us=orig,
                    tail=r["tail_ns"] / r["span_ns"],
                    weight=r["weight_wait"],
                    activation=r["act_wait"],
                    event=r["event_wait"],
                    idle="",
                    dispatch_cycles="",
                    moves=0,
                    switches=0,
                )
            )
            for case in data:
                e = data[case][key]
                t = e["timing"]["median"]
                cases[case][key] = t
                rows.append(
                    dict(
                        w=w,
                        route=route,
                        b=b,
                        case=case,
                        median_us=t,
                        tail=e["tail_ns"] / e["duration_ns"],
                        **e["wait"],
                        moves=e["moves"],
                        switches=e["switches"],
                    )
                )
        for a, b in (
            ("A0", "A1"),
            ("A1", "A2"),
            ("A2", "A3"),
            ("A3", "A4"),
            ("F1", "A1"),
            ("F4", "A4"),
            ("no_strategy", "A4"),
            ("no_migration", "A4"),
            ("no_controller", "A4"),
        ):
            ratios = [cases[a][k] / cases[b][k] for k in keys]
            table.append(
                f"| {w} | {a} → {b} | {len(keys)} | {gm(ratios):.4f} | {sum(t > 1 for t in ratios)} |"
            )
    write(OUT / "E2" / "ablation.csv", rows)
    report(
        "E2",
        table
        + [
            "",
            "[Per-case latency, wait fractions, tail, moves and switches](ablation.csv). A3 also serves as the fixed-mode leave-one-out case.",
        ],
    )


def mechanisms(data):
    rows = []
    kinds = []
    path = OUT / "E3"
    probe = load(path / "selection.json")
    cycles = probe["cycles"]
    table = [
        "# E3. Scheduling costs",
        "",
        "| Empty queue trial | Median cycles |",
        "|---|---:|",
    ]
    for k, v in cycles.items():
        table.append(f"| {k} | {v} |")
    table += [
        "",
        f"Extra cycles to scan with four independent warps and regroup amount to {cycles['chain_miss_and_warp_scans'] - cycles['chain_miss']}.",
        "",
        f"A bitmap acquisition and release took {GROUPS['pool']['pair']:.1f} ns. The depth sweep peaked at {GROUPS['pool']['peak_depth']} slots.",
        "",
        "| Slots | Bytes per ns per SM |",
        "|---:|---:|",
    ]

    def points(group, k):
        grid = GROUPS[group][k]
        return zip(grid["axes"][0], grid["values"], strict=True)

    for n, v in points("pool", "rate"):
        table.append(f"| {n} | {v:.3f} |")
    table += [
        "",
        "| Workers | Control round ns | Receipt and issue ns |",
        "|---:|---:|---:|",
    ]
    for (n, v), (_, u) in zip(
        points("control", "round"), points("control", "transfer"), strict=True
    ):
        table.append(f"| {n} | {v:.0f} | {u:.0f} |")
    reconfig = GROUPS["reconf"]
    table += ["", "| Transition | Switch ns | Arrival spread ns |", "|---|---:|---:|"]
    for key in ("a_to_b", "b_to_a"):
        table.append(
            f"| {key} | {reconfig[key + '_ns']:.0f} | {reconfig['drain_' + key + '_ns']:.0f} |"
        )
    for (w, route, b), r in data["A4"].items():
        m = r["first"]
        rows.append(
            dict(
                w=w,
                route=route,
                b=b,
                **{
                    name: m.get(name, "")
                    for name in (
                        "entry",
                        "x_ready",
                        "logits_done",
                        "counts_visible",
                        "bootstrap_done",
                        "wload",
                        "chain",
                    )
                },
                delta=m["wload"] - m["counts_visible"],
                tail=r["tail_ns"] / r["duration_ns"],
                moves=r["moves"],
                issue_delay_ns=r["transfer_to_issue_ns"][1] if r["transfer_to_issue_ns"] else "",
            )
        )
        for k, v in r["items"].items():
            kinds.append(
                dict(
                    w=w,
                    route=route,
                    b=b,
                    kind=k,
                    count=v["count"],
                    dispatch_cycles=v["dispatch"][1],
                    duration_ns=v["ns"][1],
                    dispatch_error=r["dispatch_prediction"] / v["dispatch"][1] - 1,
                )
            )
    write(path / "opening.csv", rows)
    write(path / "selection.csv", kinds)
    table += ["", "| Kind | Median of selection medians in cycles |", "|---|---:|"]
    for kind in sorted({r["kind"] for r in kinds}):
        table.append(
            f"| {kind} | {median(r['dispatch_cycles'] for r in kinds if r['kind'] == kind):.1f} |"
        )
    table += [
        "",
        "| W1 route | First wload at B=1 in µs | Worst count-to-issue through B=64 in µs | Count-to-issue at B=1024 in µs |",
        "|---|---:|---:|---:|",
    ]
    for route in ROUTES:
        rr = {r["b"]: r for r in rows if r["w"] == "W1" and r["route"] == route}
        table.append(
            f"| {route} | {rr[1]['wload'] / 1000:.3f} | {max(v['delta'] for b, v in rr.items() if b <= 64) / 1000:.3f} | {rr[1024]['delta'] / 1000:.3f} |"
        )
    tails = [r["tail"] for r in rows if r["b"] >= 16]
    table += [
        "",
        f"At B ≥ 16, {sum(t <= 0.1 for t in tails)} of {len(tails)} traced tails meet 10%. Median {pct(median(tails))}, maximum {pct(max(tails))}.",
        "",
        "[All opening markers and tail fractions](opening.csv) · [Dispatch cost by kind](selection.csv)",
    ]
    report("E3", table)


def timeline(data, times):
    path = OUT / "E4"
    text = [
        "# E4. Work and waits on W1",
        "",
        "Each row shows one worker. A column represents one of 128 equal time bins. The dominant executor-cycle category is placed at the item midpoint. Missing samples are blank. A red marker is a migration, a black marker is a mode change. The component table below reports proxies and an explicit unassigned residual.",
        "",
    ]
    names = [
        "route",
        "select",
        "weight issue",
        "activation load",
        "pack",
        "chain",
        "combine",
        "control",
        "weight wait",
        "activation wait",
        "event wait",
        "idle",
    ]
    colors = [
        "#ffffff",
        "#6495ed",
        "#875db5",
        "#c18b36",
        "#e29c50",
        "#b053a1",
        "#14796b",
        "#42509c",
        "#60534a",
        "#f8d66d",
        "#f59163",
        "#aac2de",
        "#ebeff4",
    ]
    rows = []
    for route in ("natural", "hot:8"):
        for b in (1, 64, 1024):
            key = "W1", route, b
            r = data["A4"][key]
            t = times[key]
            file = path / f"{route}-{b}.json"
            obj = load(file)
            svg = [
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 650">',
                '<rect width="1080" height="650" fill="white"/>',
                '<g font-family="sans-serif" fill="#18324b">',
                f'<text x="32" y="30" font-size="19">W1 · {route} · {b} tokens · {r["duration_ns"] / 1000:.1f} µs</text>',
            ]
            paths = defaultdict(list)
            for i, labels in enumerate(obj["labels"]):
                y = 48 + 4 * i
                if i % 20 == 0:
                    svg.append(f'<text x="12" y="{y + 5}" font-size="11">{i}</text>')
                for j, code in enumerate(labels):
                    if code:
                        paths[code].append(f"M{38 + 8 * j} {y}h8v4h-8Z")
            for code, seq in paths.items():
                svg.append(f'<path fill="{colors[code]}" d="{"".join(seq)}"/>')
            for sm, kind, ts, dst in obj["events"]:
                y = 48 + 4 * (sm if kind == 14 else dst)
                color = "#191919" if kind == 14 else "#cc183f"
                svg.append(
                    f'<circle cx="{38 + 8 * ts / obj["width_ns"]:.1f}" cy="{y}" r="1.9" fill="{color}"/>'
                )
            for i, label in enumerate(names):
                x = 38 + i % 6 * 170
                y = 590 + 25 * (i // 6)
                svg.append(
                    f'<rect x="{x}" y="{y}" width="14" height="14" fill="{colors[1 + i]}"/><text x="{x + 18}" y="{y + 12}" font-size="13">{label}</text>'
                )
            svg.append("</g></svg>")
            name = file.stem.replace(":", "-") + ".svg"
            (path / name).write_text("\n".join(svg) + "\n")
            text.append(f"![{route} at {b} tokens]({name})")
            # Average overlapping work across all worker warps. Estimate on the
            # instrumented span, then normalize to the uninstrumented duration.
            actual = t["m5"]
            gap = actual - t["sol_us"]
            opening = actual * r["first"]["wload"] / r["duration_ns"]
            tail = actual * r["tail_ns"] / r["duration_ns"]
            budget = max(0, actual - tail - opening)
            wait = r["wait"]
            activation = budget * wait["activation"]
            dispatch = budget * wait["dispatch_cycles"]
            combine = (
                budget
                * r["items"]["combine"]["executor_ns"]
                / (
                    r["duration_ns"]
                    * len(obj["labels"])
                    * (max(load_coverage()["compile.kernel.threads"]) // 32)
                )
            )
            weight = budget * wait["weight"]
            remainder = gap - opening - tail - activation - dispatch - combine - weight
            rows.append(
                dict(
                    route=route,
                    b=b,
                    us=actual,
                    lower=t["sol_us"],
                    gap=gap,
                    opening=opening,
                    weight_wait=weight,
                    activation_wait=activation,
                    combine=combine,
                    tail=tail,
                    dispatch=dispatch,
                    residual=remainder,
                )
            )
    write(path / "gap.csv", rows)
    text += [
        "",
        "[Gap reconciliation in µs](gap.csv). Opening and tail are scaled span fractions. The residual includes idle and dependency time, unsaturated bandwidth, overlapping work and trace perturbation. Weight wait alone cannot identify a bandwidth loss. The hardware counter request was denied.",
    ]
    report("E4", text)


def prediction(data, times):
    path = OUT / "E5"
    path.mkdir(exist_ok=True)
    rows = []
    for k, t in times.items():
        a = data["A4"][k]
        z = data["no_controller"][k]
        err = a["prediction"]["ns"] / 1000 / t["m5"] - 1
        rows.append(
            dict(
                w=k[0],
                route=k[1],
                b=k[2],
                pred_us=a["prediction"]["ns"] / 1000,
                actual_us=t["m5"],
                error=err,
                worker_median=z["worker_error"][1],
                tail0_ns=z["plan_tail_ns"],
                tail1_ns=a["plan_tail_ns"],
                moves=a["plan_migrations"],
                w13_median=a["chain_errors"]["w13"][1],
                w2_median=a["chain_errors"]["w2"][1],
            )
        )
    write(path / "prediction.csv", rows)
    table = [
        "# E5. Forecast error",
        "",
        "Signed error is prediction divided by observation minus one. Natural uses the internal opening and the uniform demand estimate.",
        "",
        "| Route | Median absolute layer error | Median worker error | Median tail without controller in µs | With controller in µs | Median w13 error | Median w2 error |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for route in ROUTES:
        sel = [r for r in rows if r["route"] == route]

        def mid(key):
            return median(t[key] for t in sel)

        table.append(
            f"| {route} | {pct(median(abs(r['error']) for r in sel))} | {pct(mid('worker_median'))} | {mid('tail0_ns') / 1000:.2f} | {mid('tail1_ns') / 1000:.2f} | {pct(mid('w13_median'))} | {pct(mid('w2_median'))} |"
        )
    table += [
        "",
        "[All predictions](prediction.csv). Worker summaries omit workers with zero initial price or duration. Raw logs preserve each worker's pair. The two projection rows compare page and fixed prices to a logged chain. Selection errors per item kind appear in [E3](../E3/selection.csv).",
    ]
    report("E5", table)


def load_coverage():
    return load(OUT / "coverage.json")


def coverage(data):
    path = OUT / "E6"
    path.mkdir(exist_ok=True)
    fields = load_coverage()
    docs = Path("docs/schedule.md").read_text()
    assert sorted(fields) == sorted(
        re.findall(r"^\| `((?:runtime|compile)\.[^`]+)`", docs, flags=re.M)
    )
    singleton = {
        "compile.cluster",
        "compile.kernel.page_k",
        "compile.pool.slot_bytes",
        "compile.static.placement",
        "compile.strategies",
    }
    enums = {
        "runtime.ablation.strategy": {"auto", "outer", "stream", "resident", "permute"},
        "runtime.ablation.mode": {"compute", "auto", "stream"},
        "compile.route.form": {"gemv", "mma"},
        "compile.pdl": {True, False},
        "runtime.ablation.migrate": {True, False},
    }
    rows = []
    for k, v in fields.items():
        if k in enums:
            assert set(v) == enums[k]
        assert len(v) > 1 or k in singleton, k
        desc = (
            ", ".join(str(x) for x in v)
            if isinstance(v[0], (str, bool, int))
            else "See resolved arrays"
        )
        rows.append(f"| `{k}` | {len(v)} | {desc} |")
    costs = []
    for (w, dist, b), r in data["A4"].items():
        if r["overhead"]:
            base = r["single_us"]["median"]
            costs.append(
                dict(
                    w=w,
                    route=dist,
                    b=b,
                    plain=base,
                    trace=r["trace_us"]["median"],
                    plan=r["plan_us"]["median"],
                    trace_delta=r["trace_us"]["median"] - base,
                    plan_delta=r["plan_us"]["median"] - base,
                )
            )
    write(path / "overhead.csv", costs)
    log = ((OUT.parent if ARCHIVE else OUT) / "check.log").read_text()
    passed = re.search(r"\d+ passed, \d+ skipped in [^\n]+", log)[0]
    table = [
        "# E6. Correctness and measurement overhead",
        "",
        f"Clean pytest run on {log.splitlines()[0][:7]} with {passed}. The optional checkpoint was absent. The W1 grid covers 150 cases and W2 through W5 cover another 200 including 64-token regression cases. Two single-width comparisons cover both controller settings. Stress includes two series of 1,000 graph replays.",
        "",
        f"Median single-layer latency changes over {len(costs)} points were {median(r['trace_delta'] for r in costs):.2f} µs with trace and {median(r['plan_delta'] for r in costs):.2f} µs with the device log. Host decoding and readback are outside the graph.",
        "",
        "[Per-case overhead](overhead.csv) · [Resolved arrays and scalars](../coverage.json)",
        "",
        "| Schedule field | Distinct values | Values |",
        "|---|---:|---|",
        *rows,
    ]
    report("E6", table)


def chart(section, title, values):
    width = 760
    height = len(values) * 30 + 68
    top = max(abs(v) for v in values.values()) or 1
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f9fbfb"/>',
        '<g font-family="sans-serif" fill="#17344a" font-size="14">',
        f'<text x="14" y="25" font-size="18">{title}</text>',
    ]
    for i, (label, value) in enumerate(values.items()):
        y = 44 + i * 30
        x = 330 if value >= 0 else 330 - 290 * abs(value) / top
        color = "#087f73" if value >= 0 else "#ba5339"
        svg.append(
            f'<text x="14" y="{y + 14}">{label}</text><rect x="{x:.1f}" y="{y}" width="{290 * abs(value) / top:.1f}" height="17" fill="{color}"/><text x="640" y="{y + 14}">{value:.4f}</text>'
        )
    svg.append("</g></svg>")
    (OUT / section / "summary.svg").write_text("\n".join(svg) + "\n")


def main():
    times = timing()
    data = traces()
    assert set(times) == data["A4"].keys() == data["no_controller"].keys()
    ablation(data, times)
    mechanisms(data)
    timeline(data, times)
    prediction(data, times)
    coverage(data)
    chart(
        "E1",
        "Geometric speedup over fastest eligible baseline",
        {
            w: gm(r["speedup"] for r in times.values() if r["w"] == w)
            for w in sorted({k[0] for k in times})
        },
    )
    keys = list(data["A1"])
    chart(
        "E2",
        "Median layer latency across ablation cases in µs",
        {c: median(rows[k]["timing"]["median"] for k in keys) for c, rows in sorted(data.items())},
    )
    chart("E3", "Selection cost in cycles", load(OUT / "E3" / "selection.json")["cycles"])
    chart(
        "E5",
        "Median absolute relative prediction error",
        {
            route: median(
                abs(r["prediction"]["ns"] / 1000 / times[k]["m5"] - 1)
                for k, r in data["A4"].items()
                if k[1] == route
            )
            for route in ROUTES
        },
    )
    chart(
        "E6",
        "Median graph latency in µs",
        {
            case: median(r[case]["median"] for r in data["A4"].values() if r["overhead"])
            for case in ("single_us", "plan_us", "trace_us")
        },
    )


if __name__ == "__main__":
    main()
