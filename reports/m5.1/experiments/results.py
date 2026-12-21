"""Rebuild the joined M5.1 evidence from the recorded graphs and diagnostics."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from statistics import geometric_mean as gm
from statistics import median

import numpy as np

ROUTES = ["natural", "uniform", "zipf:1.2", "hot:8"]
WORKLOADS = ["W1", "W2", "W3", "W4", "W5"]


def contents(p):
    if p.suffix == ".gz":
        with gzip.open(p, "rt") as f:
            return f.read()
    return p.read_text()


def read(p):
    return json.loads(contents(p))


def table(p, rows):
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def details(folder, lines):
    (folder / "results.md").write_text("\n".join(lines) + "\n")


def bar(folder, title, items, units=""):
    width = 800
    height = 92 + 32 * len(items)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
        f"<title>{escape(title)}</title>",
        '<rect width="100%" height="100%" rx="14" fill="#0e2437"/>',
        '<g font-family="system-ui,sans-serif" font-size="14" fill="#ecf5fa">',
        f'<text x="22" y="36" font-size="19" font-weight="bold">{escape(title)}</text>',
    ]
    maximum = max([1e-9] + [v for k, v in items])
    for i, (label, value) in enumerate(items):
        y = 66 + 32 * i
        n = max(0, value * 450 / maximum)
        parts.extend(
            [
                f'<text x="22" y="{y + 5}">{escape(label)}</text>',
                f'<rect x="211" y="{y - 8}" width="450" height="16" rx="4" fill="#23425a"/>',
                f'<rect x="211" y="{y - 8}" width="{n:.1f}" height="16" rx="4" fill="#50dabe"/>',
                f'<text x="775" y="{y + 5}" text-anchor="end">{value:.3f}{escape(units)}</text>',
            ]
        )
    (folder / "summary.svg").write_text("\n".join(parts + ["</g></svg>"]) + "\n")


def clean(stamp):
    if stamp["dirty"] or not stamp["command"] or not stamp["commit"]:
        raise ValueError(stamp)


def grid(folder):
    sign = read(folder / "env.json")["stamp"]
    clean(sign)
    rows = {}
    for f in sorted(folder.glob("W*.json")):
        data = read(f)
        stamp = data["stamp"]
        clean(stamp)
        assert (
            sign["uuid"] == stamp["uuid"]
            and data["seed"] == 919
            and sign["commit"] == stamp["commit"]
        )
        for row in data["rows"]:
            k = data["workload"], row["dist"], row["b"]
            assert k not in rows
            rows[k] = (row, stamp["versions"])
    assert len(rows) == 300
    return sign, rows


def timing(out, cal):
    folder = out / "E1"
    a, m5 = grid(folder / "reference")
    b, current = grid(folder / "current")
    assert (
        a["commit"].startswith("c24225e") and a["uuid"] == b["uuid"] and m5.keys() == current.keys()
    )
    sms = cal["device"]["num_sms"]
    rows = []
    for field, cell in cal["groups"]["stream"].items():
        x, y = cell["axes"]
        for i, depth in enumerate(x):
            for j, fraction in enumerate(y):
                rate = cell["values"][i * len(y) + j] * sms * fraction
                rows.append(
                    dict(
                        page_k=field.split("_")[-1],
                        inflight=depth,
                        sms=round(fraction * sms),
                        B_per_ns=rate,
                    )
                )
    best_rate = max(r["B_per_ns"] for r in rows if r["sms"] == sms)
    results = {}
    methods = Counter()
    tunings = []
    for k, (case, versions) in current.items():
        old = m5[k][0]
        assert case["layers"] == old["layers"]
        for field in ("active_experts", "weight_bytes", "sol_bytes", "partial_bytes_per_split"):
            assert case["traffic"][field] == old["traffic"][field], (k, field)
        assert case["traffic"]["jq_extra_bytes"] < old["traffic"]["jq_extra_bytes"]
        last = case["attempts"][-1]
        measured = last["results"]
        prev = old["attempts"][-1]["results"]["jq-default"]
        base = measured["jq-default"]
        assert prev["graph"] and base["graph"]
        eligible = [
            (d["median"], name)
            for name, d in measured.items()
            if not name.startswith("jq-") and d.get("graph") and d["source"] != "untuned"
        ]
        fastest, name = min(eligible)
        methods[name] += 1
        for method in ("sglang-triton", "vllm-triton"):
            row = measured.get(method, {})
            if row.get("source") == "tuned":
                tunings.append(
                    dict(
                        w=k[0],
                        route=k[1],
                        b=k[2],
                        method=method,
                        version=versions[method]["version"],
                        graph=row["graph"],
                        median_us=row["median"],
                        **row["config"],
                    )
                )
        lower = case["traffic"]["weight_bytes"] / best_rate / 1000
        latency = base["median"]
        results[k] = dict(
            workload=k[0],
            route=k[1],
            b=k[2],
            m5_us=prev["median"],
            m5_intermediate=old["traffic"]["jq_extra_bytes"],
            intermediate=case["traffic"]["jq_extra_bytes"],
            median_us=latency,
            p90_us=base["p90"],
            best=name,
            version=versions[name]["version"],
            source=measured[name]["source"],
            best_us=fastest,
            speedup=fastest / latency,
            m5_speedup=prev["median"] / latency,
            weight_us=lower,
            sol_ratio=latency / lower,
            compulsory_us=case["traffic"]["sol_bytes"] / best_rate / 1000,
            best_effective=case["traffic"]["weight_bytes"] / fastest / 1000,
            attempts=len(case["attempts"]),
            repeat_drift=bool(last["drift"]),
        )
    peak = max(r["best_effective"] for r in results.values())
    for r in rows:
        r["reaches_peak"] = r["B_per_ns"] >= peak
    if tunings:
        table(folder / "tuning.csv", tunings)
    table(folder / "stream.csv", rows)
    table(folder / "latency.csv", list(results.values()))
    admission = []
    for method in read(folder / "current" / "env.json")["selected"]:
        counts = Counter()
        examples = {}
        for raw in sorted((folder / "current").glob("W*.json")):
            for trial in read(raw)["admission"].get(method, []):
                if "error" in trial:
                    examples.setdefault(
                        "admission", raw.name + " " + " ".join(trial["error"].split())[:220]
                    )
        for case, _versions in current.values():
            cell = case["attempts"][-1]["results"].get(method, {})
            if not cell:
                status = "excluded"
            elif "error" in cell:
                status = "error"
            elif not cell.get("graph"):
                status = "no_graph"
            elif cell.get("source") == "untuned":
                status = "untuned"
            else:
                status = "ranked"
            counts[status] += 1
            detail = cell.get(
                "error", cell.get("capture_error", case["checks"].get(method, {}).get("error"))
            )
            if detail:
                examples.setdefault(status, " ".join(detail.split())[:220])
        admission.append(
            dict(
                method=method,
                version=versions.get(method, {}).get("version", b["commit"]),
                graph=counts["ranked"],
                untuned=counts["untuned"],
                failed=counts["error"],
                no_graph=counts["no_graph"],
                excluded=counts["excluded"],
                sample_diagnostics=json.dumps(examples, sort_keys=True),
            )
        )
    table(folder / "admission.csv", admission)
    remained = sum(r["repeat_drift"] for r in results.values())
    jq_drift = sum("jq-default" in case["attempts"][-1]["drift"] for case, _ in current.values())
    wins = [r for r in results.values() if r["speedup"] >= 1]
    lines = [
        "# E1. Layer latency",
        "",
        "## Setup",
        "",
        f"Compare `{b['commit']}` and `{a['commit']}` on GPU `{a['uuid']}`. Both runs use seed 919, identical active weights, compulsory I/O and layer counts. The reference was timed in its own environment during the same campaign. Current methods ran in forward and reverse order with admission, graph warm-up and drift detection. The ranking excludes non-graph captures and untuned configurations. [Admission, versions and rounds](current/) and [reference](reference/) include all attempts.",
        "",
        "## Results",
        "",
        f"M5.1 reached or beat the fastest eligible baseline at {len(wins)} of {len(results)} points. Speedup is the fastest external graph median divided by the M5.1 median. The M5 column compares the two Jacquard revisions.",
        "",
        "| Workload | Points | Wins | Speedup | M5 / M5.1 | Median SoL | Drift after repeat |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    graph = []
    for w in WORKLOADS:
        subset = [r for r in results.values() if r["workload"] == w]
        score = gm(r["speedup"] for r in subset)
        graph.append((w, score))
        lines.append(
            f"| {w} | {len(subset)} | {sum(r['speedup'] >= 1 for r in subset)} | {score:.4f} | {gm(r['m5_speedup'] for r in subset):.4f} | {median(r['sol_ratio'] for r in subset):.2f} | {sum(r['repeat_drift'] for r in subset)} |"
        )
    lines += [
        "",
        "![Geometric speedup](summary.svg)",
        "",
        "## Observations",
        "",
        f"[Graph eligibility by method](admission.csv) records excluded points and timing failures. Best graph counts are {', '.join(f'{k} ({v})' for k, v in methods.items())}. The full-device stream grid peaks at {best_rate:.2f} B/ns. The highest baseline effective active-weight rate is {peak:.2f} B/ns. {sum(r['reaches_peak'] for r in rows)} [stream points](stream.csv) reach that rate. Cache hits and intermediate traffic prevent interpreting effective rates as hardware counter measurements.",
        "",
        f"The [W5 uniform admission](current/W5_experts.json) rejected sglang-triton-kernels at 8 and 64 tokens. Its Triton compiler reported an error on the expert index range. The other six external candidates produced ranked graphs on W5. The environment returned an empty package version map for DeepGEMM and warned that CUDA 12.9 was recommended. The campaign used the installed toolkit. After the permitted repeat, {remained} points still had more than 3% drift in at least one method, including {jq_drift} for Jacquard. All attempts are retained. The last attempt is used throughout.",
        "",
        "The SoL diagnostic uses active weights only. [All timings](latency.csv) also include the compulsory I/O floor. The raw comparison runner uses a device-copy bandwidth for its separate diagnostic. The two graph medians are independent of this choice. Intermediate traffic excludes router partials. It falls with BF16 slots. [Triton configurations and medians](tuning.csv) list the admitted results using the archived tune.py settings. The source column separates tuned, bundled and native results. [Every slower point](../E4/slower.csv) is matched by workload, distribution and B.",
        "",
        "| Shape | Route | B | M5 µs | M5.1 µs | p90 µs | Best graph | Version | Source | Best µs | Speedup | SoL |",
        "|---|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|",
    ]
    for r in results.values():
        lines.append(
            "| {workload} | {route} | {b} | {m5_us:.2f} | {median_us:.2f} | {p90_us:.2f} | {best} | {version} | {source} | {best_us:.2f} | {speedup:.5f} | {sol_ratio:.2f} |".format(
                **r
            )
        )
    bar(folder, "Geometric speedup against the fastest admitted graph", graph, "×")
    details(folder, lines)
    return results


def observations(out):
    rows = {}
    configs = {}
    for f in sorted((out / "E2").glob("W*.jsonl*")):
        meta = read(f.with_name(f.name.split(".", 1)[0] + ".json"))
        clean(meta["stamp"])
        for line in contents(f).splitlines():
            r = json.loads(line)
            clean(r["stamp"])
            assert r["stamp"] == meta["stamp"]
            key = r["w"], r["route"], r["b"]
            case = r["case"]
            if case == "default":
                configs[key] = meta["schedule"]
            assert (key, case) not in rows
            rows[key, case] = r
    assert len(configs) == 300
    return configs, rows


def ablation(out, records):
    folder = out / "E2"
    rows = []
    groups = defaultdict(list)
    for (key, case), r in records.items():
        if "timing" not in r:
            continue
        t = r["timing"]["median"]
        same = r["attempts"][-1]["control"]["median"]
        default = records[key, "default"]["timing"]["median"]
        ratio = default / t if case in ("mixed_auto", "no_controller") else same / t
        groups[r["w"], case].append(ratio)
        rows.append(
            dict(
                workload=r["w"],
                route=r["route"],
                b=r["b"],
                case=case,
                us=t,
                p90=r["timing"]["p90"],
                layout_control_us=same,
                default_us=default,
                speedup=ratio,
                tail=r["tail_fraction"],
                moves=r["moves"],
                switches=r["changes"],
                pages=r["pages"],
                **r["wait"],
            )
        )
    table(folder / "ablation.csv", rows)
    lines = [
        "# E2. Schedule interventions",
        "",
        "## Setup",
        "",
        "W1 and W5 each use six lengths and three distributions. Each intervention runs two passes over independent layers. The same-layout control and changed schedule run ABBA, with one repeat for round drift above 3%. Trace and production timestamps come from independent launches. [Per-point medians, tails, executor wait fractions, transfers and transitions](ablation.csv) use the final attempt. JSONL files preserve both.",
        "",
        "## Results",
        "",
        "Ratios above one favor the intervention.",
        "",
        "| Case | W1 ratio | W1 wins | W5 ratio | W5 wins |",
        "|---|---:|---:|---:|---:|",
    ]
    graph = []
    for name in sorted({n for w, n in groups}):
        scores = []
        for w in ("W1", "W5"):
            sample = groups[w, name]
            assert len(sample) == 18, (w, name, len(sample))
            scores.append(f"{gm(sample):.4f} | {sum(x > 1 for x in sample)}/{len(sample)}")
        lines.append(f"| {name} | {' | '.join(scores)} |")
        if name in (
            "fixed",
            "migration_off",
            "no_controller",
            "preissue_off",
            "prefetch_off",
            "row_only",
            "self",
            "delegate",
            "half_min",
            "double_min",
            "share_weight",
            "share_activation",
        ):
            graph.append((name, gm(groups["W1", name] + groups["W5", name])))
    bar(folder, "Schedule sensitivity across W1 and W5", graph, "×")
    lines += [
        "",
        "![Ablations](summary.svg)",
        "",
        "## Observations",
        "",
        "The default menu has one active frame and no paired handler. Compiling three groups adds a second frame and changes eligible shapes and activation ranges. Restricting it to row-major tiles also removes token-major work. The packed intervention is a repeat control when every range already packs. The resident intervention changes only eligible counts. Forcing outer tiles also changes geometry. Fixed masks reserve one collective group for control, supply and combine. Other groups accept only chains.",
        "",
        "The no-controller and mixed-layout ratios use the separately compiled default. The mixed compute and stream rows compare with automatic mode on their own layout. Each paired intervention compares with its single-group counterpart at matched width on the same paired-capable layout. The automatic launch has a single cap class where resource limits exclude a mixed token-major entry. Independent instrumented samples can take different migration paths. First-page wait is a subset of page wait.",
    ]
    details(folder, lines)


def mid(x):
    return x[1] if x else None


def service_table(cal, cfg, row, grid):
    built = cfg["compile"]
    runtime = cfg["runtime"]
    rows = []
    for item in row["service"]:
        i, p = item["variant"], item["phase"]
        v = built["variants"][i]
        token = int(v["family"] == "token")
        delegated = int(runtime["tables"]["feed"][i] == "delegate")
        strategy = runtime["tables"]["strategy"]
        # All automatically chosen routed entries use a dense up operand on this profile.
        source = int(p == 1 or (not item["shared"] and strategy[0]["kind"] == "packed"))
        k = built["pool"]["page_k"][p]
        depth = built["pool"]["window"]
        pre = runtime["pool"]["preissue"]["depth"]
        key = (k, depth, pre, v["N"], v["S"], token, 0, source, delegated)
        actual = item["ns"] / item["pages"]
        measured = grid.get(key)
        rows.append(
            dict(
                phase=p,
                shared=item["shared"],
                variant=i,
                family=v["family"],
                n=v["N"],
                s=v["S"],
                k=k,
                d=depth,
                pre=pre,
                source=source,
                delegate=delegated,
                fragments=item["count"],
                pages=item["pages"],
                page_ns=actual,
                e0_ns=measured,
                service_ratio=actual / measured if measured else None,
                error10=item["service_error"][0],
                error50=item["service_error"][1],
                error90=item["service_error"][2],
            )
        )
    return rows


def mechanisms(out, records, configs, cal):
    folder = out / "E3"
    folder.mkdir(exist_ok=True)
    grid = {}
    for r in read(Path("reports/m5.1/experiments/E0/p14_fragments.json"))["rows"]:
        if r["status"] == "ok" and r["active"] == cal["device"]["num_sms"]:
            grid[
                tuple(
                    r[k]
                    for k in ("k", "depth", "pre", "n", "s", "token", "pair", "source", "delegate")
                )
            ] = median(r["ns"])
    rows = []
    services = []
    for key, cfg in configs.items():
        row = records[key, "default"]
        t = row["stamps_ns"]
        tags = dict(w=key[0], route=key[1], b=key[2])
        stamp = dict(
            zip(
                (
                    "entry",
                    "ready",
                    "logits",
                    "counts",
                    "bootstrap",
                    "page",
                    "chain",
                    "finish",
                    "exit",
                    "tail",
                    "bootstrap_local",
                ),
                t,
                strict=True,
            )
        )
        rows.append(
            dict(
                **tags,
                **stamp,
                x_to_logits=t[2] - t[1],
                counts_to_page=t[5] - t[3],
                bootstrap_delta=t[4] - t[3],
                prime=t[5] - t[4] if t[5] >= t[4] else None,
                statically_issued=t[5] < t[2],
                transition=mid(row["transition_ns"]),
                pickup=mid(row["pickup_ns"]),
                move_issue=mid(row["transfer_to_issue_ns"]),
                blocked=row["blocked"],
                last_miss_to_ready=mid(row["blocked_ns"]),
                wait_p50=median(row["wait_ns"]),
                wait_p90=float(np.percentile(row["wait_ns"], 90)),
                changes=row["changes"],
                moves=row["moves"],
                leases=row["leases"],
            )
        )
        services.extend(dict(**tags, **s) for s in service_table(cal, cfg, row, grid))
    table(folder / "opening.csv", rows)
    table(folder / "service.csv", services)
    lines = [
        "# E3. Opening and service costs",
        "",
        "## Setup",
        "",
        "All times in [opening.csv](opening.csv) are ns relative to the first CTA entry. Each timestamp is the median of nine graph observations after warm-up. The first page and chain exclude zero values. The finish is the latest useful worker finish. Tail excludes the controller. The bootstrap_delta column uses differences of grid minima. bootstrap_local uses the median within-CTA difference.",
        "",
        "## Results",
        "",
        "| Workload | Route | B | Ready to logits µs | Counts µs | Bootstrap µs | First page µs | First chain µs | Counts to page µs |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if (
            r["w"] in ("W1", "W5")
            and r["route"] in ("natural", "uniform")
            and r["b"] in (1, 64, 1024)
        ):
            lines.append(
                f"| {r['w']} | {r['route']} | {r['b']} | "
                + " | ".join(
                    f"{r[x] / 1000:.3f}"
                    for x in (
                        "x_to_logits",
                        "counts",
                        "bootstrap_local",
                        "page",
                        "chain",
                        "counts_to_page",
                    )
                )
                + " |"
            )

    def final_probe(name):
        raw = read(folder / f"calibration_{name}.json")
        clean(raw["stamp"])
        assert raw["stamp"]["commit"] == row["stamp"]["commit"]
        return raw["group"]

    control = final_probe("control")
    reconf = final_probe("reconf")
    lines += ["", "| Workers | Decision µs | CAS to issue µs |", "|---:|---:|---:|"]
    for w, rd, delay in zip(
        control["round"]["axes"][0],
        control["round"]["values"],
        control["transfer"]["values"],
        strict=True,
    ):
        lines.append(f"| {w} | {rd / 1000:.3f} | {delay / 1000:.3f} |")
    matched = [r["service_ratio"] for r in services if r["service_ratio"]]
    lines += [
        "",
        f"[Fragment services](service.csv) have {len(matched)} exact geometry and supply matches among {len(services)} phase and variant aggregates. Median production time per page divided by E0 service is {median(matched):.3f}. The quotient includes the production epilogue and trace. The P14 sweep uses an eight-page segment with its own reduction sink. Shared up chains gather contiguous rows. The comparison cell gathers from a token list.",
        "",
    ]
    for key, description in (
        ("transition", "Gap between chains on one executor"),
        ("pickup", "Delegated feed pickup"),
        ("move_issue", "Transfer to issue"),
        ("last_miss_to_ready", "Last observed failed acquire to hidden publication"),
    ):
        values = [r[key] for r in rows if r[key] is not None]
        if values:
            lines.append(
                f"- {description} has a median of {median(values):.1f} ns over {len(values)} nonempty case medians."
            )
        else:
            lines.append(f"- {description} has no events in this sample.")
    lines += [
        "",
        f"Register transitions cost {reconf['a_to_b_ns']} and {reconf['b_to_a_ns']} ns in the two isolated directions, before drain. [Raw samples](calibration_reconf.json).",
        "",
        "![Time to first page](summary.svg)",
        "",
        "## Observations",
        "",
        "The [M5 diagnosis](reference.md) isolated an unsplit route operation. The new observations are production timestamps with the selected split count. The old diagnostic used trace markers. Their difference is descriptive. Bootstrap uses twelve block barriers. Shared work can issue before logits. Its negative counts-to-page interval is intentional. The static timestamp does not identify the later routed page. The [isolated controller probe](calibration_control.json) uses synthetic progress, while the transfer column in the opening data comes from actual migrations. Missing entries mean no observations. The transition column spans any intervening work, including combine and control.",
    ]
    details(folder, lines)
    bar(
        folder,
        "W1 median time to first page across lengths",
        [
            (
                route,
                median(r["page"] for r in rows if r["w"] == "W1" and r["route"] == route) / 1000,
            )
            for route in ROUTES
        ],
        " µs",
    )
    return rows, services


def prediction(out, records, configs, times, services):
    folder = out / "E5"
    folder.mkdir(exist_ok=True)
    rows = []
    worker_rows = []
    for k in configs:
        r = records[k, "default"]
        pred = r["prediction"]
        no = records[k, "no_controller"]
        actual = times[k]["median_us"] * 1000
        observed = no["observed_ns"]
        forecast = no["predicted_ns"]
        errors = []
        for i, (o, p) in enumerate(zip(observed, forecast, strict=True)):
            if p and o:
                errors.append(abs(p / o - 1))
                worker_rows.append([*k, i, p, o, p / o - 1])
        rows.append(
            dict(
                w=k[0],
                route=k[1],
                b=k[2],
                predicted=pred["ns"],
                observed=actual,
                signed=pred["ns"] / actual - 1,
                abs_error=abs(pred["ns"] / actual - 1),
                worker_median=median(errors),
                worker_p90=float(np.percentile(errors, 90)),
                **{key: v for key, v in pred.items() if key.endswith("_ns")},
            )
        )
    table(folder / "prediction.csv", rows)
    with (folder / "workers.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["w", "route", "b", "worker", "predicted_ns", "observed_ns", "signed_error"]
        )
        writer.writerows(worker_rows)
    lines = [
        "# E5. Model validation",
        "",
        "## Setup",
        "",
        "The compiler estimates complete layer latency in ns. Compare its prediction against the uninstrumented default graph. For natural routes the compiler uses the internal opening and uniform demand. Per-worker predictions use no controller. The observed interval starts at the earliest bootstrap log mark and ends at the worker's last lease completion. Workers with zero predicted or elapsed work are excluded. [Signed worker errors](workers.csv) use predicted divided by measured minus one.",
        "",
        "## Results",
        "",
        "| Workload | Route | Layer median absolute error | Layer p90 | Worker median absolute error |",
        "|---|---|---:|---:|---:|",
    ]
    for w in WORKLOADS:
        for route in ROUTES:
            subset = [r for r in rows if r["w"] == w and r["route"] == route]
            a = [r["abs_error"] for r in subset]
            lines.append(
                f"| {w} | {route} | {median(a):.2%} | {np.percentile(a, 90):.2%} | {median(r['worker_median'] for r in subset):.2%} |"
            )
    lines += [
        "",
        "| Phase | Family | Median p10 | Median p50 | Median p90 |",
        "|---|---|---:|---:|---:|",
    ]
    for p, f in sorted({(s["phase"], s["family"]) for s in services}):
        subset = [s for s in services if s["phase"] == p and s["family"] == f]
        lines.append(
            f"| {('w13', 'w2')[p]} | {f} | "
            + " | ".join(
                f"{median(s[k] for s in subset):.2%}" for k in ("error10", "error50", "error90")
            )
            + " |"
        )
    lines += [
        "",
        "![Prediction errors](summary.svg)",
        "",
        "## Observations",
        "",
        "[Per-case predictions](prediction.csv) retain all modeled terms. Service errors are signed percentiles of (fixed plus page price) divided by observed chain duration minus one. [Service breakdown](../E3/service.csv) separates phases and variants. The service estimate omits extra local scheduling intervals. The timed chain includes its tail. Worker estimates include neither log writes nor sampled contention. Comparing opening, chain and last-wave residuals separately is necessary before changing isolated prices. [Calibration protocol](../../../../docs/calibration.md) and [fit quality](fits.md).",
    ]
    details(folder, lines)
    bar(
        folder,
        "Median absolute layer prediction error",
        [(w, 100 * median(r["abs_error"] for r in rows if r["w"] == w)) for w in WORKLOADS],
        "%",
    )


def timeline(folder, r):
    path = folder / f"{r['w']}-{r['route']}-{r['b']}.json"
    trace = read(path)
    clean(trace["stamp"])
    scale = 865 / trace["duration_ns"]
    height = 120 + len(trace["by_sm"]) * 6
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 {height}">',
        '<rect width="100%" height="100%" fill="#102739"/>',
        '<g font-family="system-ui,sans-serif" font-size="13" fill="#dcf4fa">',
        f'<text x="30" y="29" font-size="18">{path.stem} · traced phase spans per worker</text>',
        '<text x="30" y="53">Up projection in green · Down projection in gold · Migration in pink · Mode change in white</text>',
    ]
    for i in range(6):
        x = 70 + i * 173
        parts.extend(
            [
                f'<path d="M{x} 85V{height - 25}" stroke="#385265"/>',
                f'<text x="{x}" y="76" text-anchor="middle">{trace["duration_ns"] * i / 5000:.1f} µs</text>',
            ]
        )
    for i, row in enumerate(trace["by_sm"]):
        y = 90 + 6 * i
        if i % 10 == 0:
            parts.append(f'<text x="52" y="{y + 5}" text-anchor="end">{i}</text>')
        for p, (name, color) in enumerate((("w13", "#46d6b6"), ("w2", "#ffcd73"))):
            phase = row["phases"][name]
            if phase["begin_ns"] is None:
                continue
            x = 70 + phase["begin_ns"] * scale
            w = max(0.6, (phase["end_ns"] - phase["begin_ns"]) * scale)
            parts.append(
                f'<rect x="{x:.1f}" y="{y + 2 * p}" width="{w:.1f}" height="2" fill="{color}"/>'
            )
    for move in trace["moves"]:
        parts.append(
            f'<circle cx="{70 + move["time_ns"] * scale:.2f}" cy="{92 + 6 * move["destination"]}" r="2" fill="#ff6393"/>'
        )
    for worker, t in trace["changes"]:
        parts.append(
            f'<circle cx="{70 + t * scale:.2f}" cy="{92 + 6 * worker}" r="2" fill="white"/>'
        )
    path.with_suffix(".svg").write_text("\n".join(parts + ["</g></svg>"]) + "\n")


def gap(out, records, configs, times, cal):
    folder = out / "E4"
    folder.mkdir(exist_ok=True)
    rows = []
    workers = []
    figures = []
    pack = cal["groups"]["strategy"]["pack"]
    reduce = cal["groups"]["reduce"]
    merge_ns = sum(
        reduce[k]["values"][len(reduce[k]["axes"][1]) - 1] for k in ("write", "release", "sum")
    )
    next_step = {
        "opening": "separate packing, select and distributed scan with the same router",
        "datapath": "sweep window size and compare E0 dense service at this page geometry",
        "dependency": "compare no-controller overlap with the blocked down-prefetch trace",
        "activation": "compare gather and packing at fixed width",
        "merge_combine": "time matching partial sizes and the final reduction separately",
        "tail": "vary lease minimum and migration horizon at this distribution",
        "scheduling": "compare fixed masks, self supply and controller removal",
        "residual": "sample worker idle intervals and repeat with permitted DRAM counters",
    }
    for k, cfg in configs.items():
        r = records[k, "default"]
        if r["timeline"]:
            timeline(folder, r)
            figures.append(f"{r['w']}-{r['route']}-{r['b']}")
            for i, ((up, down, both), wait, stamps) in enumerate(
                zip(r["overlap"], r["wait_ns"], r["worker_stamps_ns"], strict=True)
            ):
                workers.append(
                    dict(
                        w=k[0],
                        route=k[1],
                        b=k[2],
                        worker=i,
                        w13_experts=up,
                        w2_experts=down,
                        common=both,
                        ready_gap_ns=wait,
                        first_page_ns=stamps[5],
                        first_chain_ns=stamps[6],
                        finish_ns=stamps[7],
                    )
                )
        t = times[k]
        actual = t["median_us"]
        lower = t["weight_us"]
        opening = actual * r["stamps_ns"][4] / r["stamps_ns"][8]
        tail = actual * r["tail_fraction"]
        steady = max(0, actual - opening - tail)
        dependency = steady * np.mean(r["wait_ns"]) / max(max(r["observed_ns"]), 1)
        packing = (
            r["packed_tokens"]
            * pack["values"][pack["axes"][0].index(64)]
            * cfg["limits"]["hidden"]
            / 4096
            / 1000
        )
        merge = r["split_units"] * merge_ns / len(r["observed_ns"]) / 1000
        items = dict(
            opening=opening,
            datapath=max(0, steady * r["wait"]["page_wait"] - lower),
            dependency=dependency,
            activation=packing,
            merge_combine=steady * r["combine_fraction"] + merge,
            tail=tail,
            scheduling=steady * r["control_fraction"],
        )
        items["residual"] = actual - lower - sum(items.values())
        delta = actual - t["best_us"]
        excess = t["best_us"] - lower
        assert abs(sum(items.values()) - excess - delta) < 1e-6
        dominant = max(items, key=items.get)
        interventions = {}
        for name in (
            "half_min",
            "double_min",
            "self",
            "fixed",
            "mixed_auto",
            "stream",
            "row_only",
            "migration_off",
            "no_controller",
            "preissue_off",
            "prefetch_off",
            "outer",
        ):
            other = records.get((k, name), {})
            if "timing" in other:
                ratio = (
                    r["timing"]["median"]
                    if name in ("mixed_auto", "no_controller")
                    else other["attempts"][-1]["control"]["median"]
                ) / other["timing"]["median"]
                interventions[name] = ratio
        high = max(interventions, key=interventions.get) if interventions else None
        plan = records[k, "no_controller"]
        contributors = list(items)
        contributors.remove("residual")
        largest = max(contributors, key=items.get)
        facts = {
            "opening": f"bootstrap ends at {r['stamps_ns'][4] / 1000:.2f} us",
            "datapath": f"full wait accounts for {r['wait']['page_wait']:.1%} of executor cycles",
            "dependency": f"{r['blocked']} down leases reported a failed acquire",
            "activation": f"{r['packed_tokens']} token assignments packed",
            "merge_combine": f"{r['split_units']} split units and {r['combine_fraction']:.1%} combine cycles",
            "tail": f"worker tail spans {r['tail_fraction']:.1%} of the layer",
            "scheduling": f"{r['control_fraction']:.1%} control cycles and {r['moves']} traced migrations",
        }
        reason = facts[largest]
        if dominant == "residual":
            reason = f"unresolved residual, largest named estimate is {largest}, " + reason
        if high:
            reason += f", {high} tested at {interventions[high]:.3f}x vs its control"
        rows.append(
            dict(
                w=k[0],
                route=k[1],
                b=k[2],
                us=actual,
                floor=lower,
                best=t["best"],
                best_us=t["best_us"],
                gap_us=delta,
                floor_gap=actual - lower,
                **items,
                baseline_above_floor=excess,
                dominant_estimate=dominant,
                diagnostic=reason,
                top_named=largest,
                idle_cycles_fraction=r["wait"]["idle"],
                page_wait_fraction=r["wait"]["page_wait"],
                chain_ns_per_page=r["chain_ns"] / r["pages"],
                transition_p50_ns=mid(r["transition_ns"]),
                with_controller_log_ns=max(r["observed_ns"]),
                without_controller_log_ns=max(plan["observed_ns"]),
                with_both_intervals=sum(a > 0 and b > 0 for a, b, c in r["overlap"]),
                workers=len(r["overlap"]),
                workers_sharing_experts=sum(c > 0 for a, b, c in r["overlap"]),
                excluded="input or layer-count mismatch and failed graph admission",
                next_experiment=next_step[dominant],
            )
        )
    table(folder / "workers.csv", workers)
    table(folder / "gap.csv", rows)
    slower = [r for r in rows if r["gap_us"] > 0]
    if slower:
        table(folder / "slower.csv", slower)
    lines = [
        "# E4. Worker timelines and gap analysis",
        "",
        "## Setup",
        "",
        "E1 supplies the uninstrumented median and active-weight floor. Separate runs with the same inputs supply production timestamp fractions, a lease log and an executor trace. [Worker records](workers.csv) include the intersection of the initial expert sets in both phases and the observed readiness gap. Each timeline shows the first-to-last span on a worker. Intervals between fragments can contain other work. Markers denote transfers to the worker and register switches.",
        "",
        "## Results",
        "",
        "| Workload | Slower points | Median gap µs at slower points | Most frequent largest term |",
        "|---|---:|---:|---|",
    ]
    for w in WORKLOADS:
        sample = [r for r in slower if r["w"] == w]
        if sample:
            lines.append(
                f"| {w} | {len(sample)} | {median(r['gap_us'] for r in sample):.2f} | {Counter(r['dominant_estimate'] for r in sample).most_common(1)[0][0]} |"
            )
        else:
            lines.append(f"| {w} | 0 | — | — |")
    lines += [
        "",
        f"The residual was the largest term for {sum(r['dominant_estimate'] == 'residual' for r in slower)} of {len(slower)} slower inputs. Among named terms, the tail was largest at {sum(r['top_named'] == 'tail' for r in slower)} inputs. Neither rank proves causation. The raw executor idle-cycle column and the gap between consecutive chains are independent indicators of unfilled execution time. A chain gap can include useful work. Adding it to the estimate would double count some of the other terms.",
        "",
        "[All points](gap.csv) and [every slower case](slower.csv) include the leading estimate, the largest named term, a measured diagnostic, ruled-out input or admission errors and a follow-up experiment. The diagnostic quotes the fastest tested E2 intervention when available. Ratios below unity favor the control. Short interventions can be within run-to-run noise. Logged finish times include logging costs. All values are in µs. Each row reconciles both to the streaming floor and to its own fastest baseline.",
        "",
        "## Observations",
        "",
        "The decomposition is diagnostic. Only the total difference between matched medians is measured directly. Opening uses the fraction through bootstrap and tail uses the latest minus median useful completion fraction. The remaining span scales the trace shares for control, combine and page waits. The data-path term takes only page wait above the entire floor, clipped at zero. It cannot identify the actual bandwidth loss. The dependency proxy uses the mean positive gap from a worker's last up completion to the first ready down dependency, normalized to the logged span. It misses later stalls and can include work before a migrated lease arrives.",
        "",
        "Activation charges the measured parallel packing cost for each packed token, scaled to hidden length. The merge estimate charges the largest calibrated two-part service per split unit divided by worker count. The signed residual captures overlap, unclassified gaps, partial size mismatch, and measurement perturbation. Negative residuals indicate over-attribution. The baseline's own excess above the floor is subtracted as a single term. The logs cannot uniquely assign another implementation's latency to Jacquard operations. Direct DRAM and cache traffic requires profiling permission. The [permission test](counters.log) returned ERR_NVGPUCTRPERM. The E2 trace and timestamp fractions are measured on a separate H800 from the E1 graph comparison.",
        "",
    ]
    for name in sorted(figures):
        lines += [
            "",
            f"### {name}",
            "",
            f"![{name} timeline]({name}.svg)",
            "",
            f"[Intervals, wait cycles and events]({name}.json)",
        ]
    details(folder, lines)


def correctness(out, records):
    folder = out / "E6"
    coverage = read(out / "coverage.json")
    doc = Path("docs/schedule.md").read_text()
    import re

    expected = set(re.findall(r"^\| `((?:compile|runtime)\.[^`]+)`", doc, re.M))
    assert set(coverage) == expected
    log = (out / "check.log").read_text()
    passed = re.search(r"(\d+) passed, (\d+) skipped in", log)
    assert passed and "All checks passed!" in log
    combine = (folder / "combine.log").read_text()
    metrics = re.search("BF16 combine (max_abs_slots=.*)", combine)[1]
    rows = []
    for (k, _name), r in records.items():
        if not r["overhead"]:
            continue
        base = r["single_us"]["median"]
        data = dict(w=k[0], route=k[1], b=k[2], graph=base)
        for kind in ("timestamps", "plan", "trace"):
            data[kind] = r[kind + "_us"]["median"]
            data[kind + "_delta"] = data[kind] - base
        rows.append(data)
    table(folder / "overhead.csv", rows)
    lines = [
        "# E6. Correctness and observability",
        "",
        "## Setup",
        "",
        "Use the clean [gate](../../check.log) at the measured code revision. Each diagnostic overhead uses separate single-layer graphs on the same device and data. The timings exclude host decoding. The log path includes allocating and zeroing the output via graph capture.",
        "",
        "## Results",
        "",
        f"The Python suite passed {passed[1]} tests with {passed[2]} skip. The checkpoint variable was unset. The primary grid has 150 W1 cases and another 200 cases on W2–W5 including an extra length of 64. Both controller counts run the property checker, repeated calls and graph replay. One stress case runs two routes, each with 1,000 eager calls and 1,000 replays. It checks every ledger for one issue and a completion per expected ID. Complete plancheck runs before and after the repeated calls. No test tolerance changed.",
        "",
        f"[BF16 slot test](combine.log) reported `{metrics}`. Slot error measures the ordered FP32 sum of rounded contributions against the unrounded sum. Output error adds final BF16 storage. The CUDA test also checks equality to the rounded-slot oracle under independently delayed arrivals. The graph comparison records end-to-end errors in [admission data](../E1/current/).",
        "",
        "| Equal-cut comparison | Scope | Result |",
        "|---|---|---|",
        "| Row N = 8, 16, 32 | W1 B=64, all-same, both controller counts | Bitwise equal |",
        "| Token as M vs row | test_token_m at matched cuts | Bitwise equal |",
        "| Weight sharing vs single row N=16 | test_pairs with matched cuts | Bitwise equal |",
        "| Activation sharing vs S=2 | test_pairs with matched cuts | Bitwise equal |",
        "| Other family pairs or changes of cuts | No matched grouping | Unconfirmed, numerical reference where exercised |",
        "",
        "| Instrument | Median incremental µs | p10 | p90 |",
        "|---|---:|---:|---:|",
    ]
    graph = []
    for label in ("timestamps", "plan", "trace"):
        a = [r[label + "_delta"] for r in rows]
        graph.append((label, median(a)))
        lines.append(
            f"| {label} | {median(a):.3f} | {np.percentile(a, 10):.3f} | {np.percentile(a, 90):.3f} |"
        )
    lines += [
        "",
        "![Instrumentation](summary.svg)",
        "",
        "## Field coverage",
        "",
        "[Machine-readable values](../coverage.json) are collected from actual launches. Array and object entries are distinct complete values. Only the launch cluster, fixed placement and complete strategy list are specified as singleton fields.",
        "",
        "| Schedule field | Distinct | Values or range |",
        "|---|---:|---|",
    ]
    for field, v in sorted(coverage.items()):
        if isinstance(v[0], (int, float, str)):
            desc = ", ".join(str(x) for x in sorted(v)) if len(v) <= 8 else f"{min(v)}–{max(v)}"
        else:
            desc = "See recorded arrays"
        lines.append(f"| `{field}` | {len(v)} | {desc} |")
    lines += [
        "",
        "## Observations",
        "",
        "[Overhead measurements](overhead.csv) include noise and independent migration decisions. Diagnostic builds can change scheduling and register use. A timed trace is never ranked with ordinary graphs. A finite stress test cannot establish liveness for all possible zero-horizon transfer sequences.",
    ]
    details(folder, lines)
    bar(folder, "Median instrumentation cost per layer", graph, " µs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--diagnostics", action="store_true", help="Build E2, E3 and E6 before comparison completes"
    )
    args = parser.parse_args()
    out = args.out
    cal = read(next(Path("calibration").glob("*.json")))
    configs, records = observations(out)
    ablation(out, records)
    _, services = mechanisms(out, records, configs, cal)
    correctness(out, records)
    if not args.diagnostics:
        times = timing(out, cal)
        gap(out, records, configs, times, cal)
        prediction(out, records, configs, times, services)


if __name__ == "__main__":
    main()
