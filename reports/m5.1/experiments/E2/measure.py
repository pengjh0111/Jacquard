"""Measure graph sensitivity, production timestamps, lease logs and fragment intervals."""

import argparse
import json
import re
from collections import defaultdict
from functools import partial
from pathlib import Path
from statistics import median

import jacquard as jq
import numpy as np
import torch
from compare.run import LENGTHS, Dataset
from compare.workloads import SPECS
from jacquard.tools.schedule_report import compare
from jacquard.tools.trace import NAMES
from jqbench import engines, env, trace
from jqbench.timing import time_calls

ABLATE = (1, 4, 16, 64, 256, 1024)
ROUTES = ("natural", "uniform", "zipf:1.2", "hot:8")


def cases(schedule, experiment):
    runtime = schedule["runtime"]
    cfg = schedule["compile"]
    end = schedule["limits"]["max_tokens"]

    def row(n, kind, stop=end):
        return dict(
            end=stop,
            width=n,
            S=2 if kind == "outer" else 1,
            kind=kind,
            resident_width=8,
            outer_width=8,
        )

    if experiment == "no_controller":
        yield experiment, {}
        return
    if experiment == "pairs":
        for sharing, n, strategy in (("weight", 16, "stream"), ("activation", 8, "outer")):
            r = row(n, strategy)
            yield "single_" + sharing, {"tables.strategy": [r]}
            yield "share_" + sharing, {"tables.strategy": [dict(r, sharing=sharing)]}
        return
    if experiment == "mixed":
        yield "mixed_auto", {}
        for mode in ("compute", "stream"):
            yield "mixed_" + mode, {"ablation.mode": mode}
        return
    yield "default", {}
    ctrl = runtime["control"]
    for key, value in [
        ("horizon", 0),
        ("horizon", 2 * ctrl["horizon"]),
        ("move_limit", 1),
        ("move_limit", 2 * ctrl["move_limit"]),
        ("alpha", ctrl["alpha"] // 2),
        ("spin", ctrl["spin"] * 2),
        ("pool_threshold", ctrl["pool_threshold"] * 2),
    ]:
        label = "pool_threshold_double" if key == "pool_threshold" else f"{key}_{value}"
        yield label, {"control." + key: value}
    for scale in (0, 2):
        yield (
            f"H_{scale}",
            {"control.hysteresis": [dict(r, ns=scale * r["ns"]) for r in ctrl["hysteresis"]]},
        )
    yield "pool_fraction", {"phi": 256}
    yield "migration_off", {"ablation.migrate": False}
    minimum = runtime["lease"]["min_per_worker"]
    yield "half_min", {"lease.min_per_worker": max(1, minimum // 2)}
    yield "double_min", {"lease.min_per_worker": minimum * 2}
    yield "preissue_off", {"pool.preissue.depth": 0}
    yield "prefetch_off", {"prefetch.w2_pages": 0}
    yield "double_poll", {"worker.poll": runtime["worker"]["poll"] * 2}
    for feed in ("self", "delegate"):
        yield feed, {"tables.feed": [feed] * len(cfg["variants"])}
    for mode in ("compute", "stream")[: len(cfg["modes"])]:
        yield "force_" + mode, {"ablation.mode": mode}
    for kind in ("packed", "stream"):
        yield kind, {"ablation.strategy": kind}
    # Restrict the table to compiled row handlers on the same launch.
    width = max(cfg["entries"][0]["widths"])
    by_count = runtime["tables"]["strategy"]
    replacement = [row(width, r["kind"], r["end"]) if "token_rows" in r else r for r in by_count]
    yield "row_only", {"tables.strategy": replacement}
    yield "outer", {"tables.strategy": [row(8, "outer")]}
    eligible = [row(8, "resident", 8)] + [entry for entry in by_count if entry["end"] > 8]
    yield "resident_eligible", {"tables.strategy": eligible}
    # One group can only supply, combine and run control. All others only claim chains.
    yield (
        "fixed",
        {"ablation.capability_masks": [208] * 4 + [32] * (cfg["kernel"]["threads"] // 32 - 4)},
    )


def load(path):
    return torch.load(path, map_location="cuda", weights_only=True, mmap=True)


def build(ds, mode, experiment, traced, layers, root):
    spec = engines.routed(ds.spec, mode)
    config = {"controllers": int(experiment != "no_controller")}
    if experiment == "mixed":
        config["kernel"] = {"warpgroups": 3}
    if experiment == "pairs":
        config.update(
            kernel={"warpgroups": 2},
            fragments={"capacity": 1},
            pool={"window": 2, "page_k": [64, 64]},
        )
    if traced:
        config["trace_records"] = 8192 if ds.key == "W4" else 4096
    path = root / "artifacts" / ds.key / mode / experiment / ("trace" if traced else "production")
    if experiment == "pairs":
        schedule = jq.compile(spec, schedule={"compile": config}).schedule
        built = schedule["compile"]
        tables = schedule["runtime"]["tables"]
        built["modes"].append(dict(built["modes"][0], executors=["pair", "pair"]))
        for sharing in ("weight", "activation"):
            built["variants"].append(dict(family="share_" + sharing, N=8, S=1))
            for key in ("page_cost", "merge_cost", "chain_fixed"):
                tables[key].extend(tables[key][-2:])
            tables["mode"].append(0)
            tables["feed"].append("self")
    else:
        schedule = {"compile": config}
    artifact = jq.compile(spec, schedule=schedule, trace=traced, out_dir=str(path))
    engine = jq.Engine(artifact, num_layers=layers)
    for i in range(layers):
        state = load(ds.state(i))
        engine.set_layer(i, {w["name"]: state[w["param"]] for w in artifact.manifest["weights"]})
        del state
    return engine


def bindings(engine, data, layers):
    x = data["x"]
    valid = torch.tensor(len(x), device="cuda", dtype=torch.int32)
    args = dict(hidden=x, valid_tokens=valid)
    special = ()
    method = engine.forward
    if "ids" in data:
        special = data["ids"], data["weights"]
        args.update(topk_ids=data["ids"], topk_weights=data["weights"])
        method = engine.forward_routed
    calls = [partial(method, i, x, *special, valid) for i in range(layers)]
    log = partial(
        jq._C.dump_plan, engine._handle, 0, x, valid, data.get("ids", x), data.get("weights", x)
    )
    return calls, log, args


def pct(values):
    return np.percentile(values, [10, 50, 90]).tolist() if len(values) else []


def observe(engine, args, row, out):
    kernel = engine.artifact.manifest["kernels"][0]
    times = torch.empty((kernel["grid"], 9), dtype=torch.int64, device="cuda")
    call = partial(engine.observe, 0, timestamps=times, **args)
    if row["overhead"]:
        row["timestamps_us"] = time_calls([call])
    stream = torch.cuda.current_stream()
    call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        call()
    samples = []
    for i in range(12):
        graph.replay()
        if i < 3:
            continue
        m = times.cpu().numpy()
        start = int(m[:, 0].min())
        a = m[: kernel["workers"]]

        def first(index, a=a, start=start):
            pos = a[:, index]
            return int(pos[pos > 0].min()) - start

        stamps = [int(m[:, i].min()) - start for i in range(5)] + [
            first(5),
            first(6),
            int(a[:, 7].max()) - start,
            int(m[:, 8].max()) - start,
        ]
        ends = np.where(a[:, 7] > 0, a[:, 7], a[:, 4])
        samples.append(
            stamps + [int(ends.max() - np.median(ends)), int(np.median(m[:, 4] - m[:, 3]))]
        )
    row["stamps_ns"] = np.median(samples, axis=0).tolist()
    row["tail_fraction"] = median(r[9] / r[8] for r in samples)
    if row["case"] == "default":
        row["opening_samples_ns"] = samples
        if row["timeline"]:
            row["worker_stamps_ns"] = np.where(a > 0, a - start, 0).tolist()


def forecast(engine, args, row):
    plan = engine.dump_plan(row["b"], args)
    stats = compare(plan)
    workers = stats["workers"]
    leases = plan["leases"]
    actual = [r["finish_ns"] for r in workers]
    predicted = [r["initial_cost"] for r in workers]
    delays = [
        leases[t["id"]]["issue_ns"] - t["transfer_ns"]
        for t in plan["migrations"]
        if t["transfer_kind"] == 1
    ]
    row.update(
        worker_error=pct([p / a - 1 for p, a in zip(predicted, actual, strict=True) if p and a]),
        observed_ns=actual,
        predicted_ns=predicted,
        plan_moves=stats["migrations"],
        plan_grants=stats["grants"],
        transfer_to_issue_ns=pct(delays),
        switches=len(plan["mode_changes"]),
        leases=len(leases),
    )
    if row["case"] != "default":
        return
    counts = defaultdict(int)
    for token in plan["ids"]:
        for expert in token:
            if expert >= 0:
                counts[expert] += 1
    shared = plan["layer"]["experts"]
    packed = set()
    overlap = []
    lag = []
    bound = []
    # Last failed acquire to producer publication is a lower bound on
    # observed dependency latency, not the duration of exclusive SM stalls.
    owner = [[set(), set()] for _ in workers]
    last_up = [w["bootstrap_ns"] for w in workers]
    first_ready = [None] * len(workers)
    for r in leases:
        w = r["executor"]
        if r["owner"] < len(workers):
            owner[r["owner"]][r["projection"]].add(r["expert"])
        if not r["projection"]:
            last_up[w] = max(last_up[w], r["end_ns"])
            if r["strategy"] == 3:
                packed.add(r["expert"])
            continue
        offset = r["offset"] - r["block"] * r["width"]
        if r["expert"] == shared:
            offset = sum(counts.values())
        ready = max(
            plan["hidden_ns"][offset + (i % r["blocks"]) * r["width"]]
            for i in range(r["begin"], min(r["end"], r["begin"] + r["blocks"]))
        )
        if r["blocked_ns"]:
            lag.append(max(0, ready - r["blocked_ns"]))
        first_ready[w] = min(first_ready[w] or ready, ready)
    for w, (a, b) in enumerate(owner):
        overlap.append([len(a), len(b), len(a & b)])
        bound.append(max(0, (first_ready[w] or 0) - last_up[w]))
    row.update(
        overlap=overlap,
        wait_ns=bound,
        blocked_ns=pct(lag),
        blocked=len(lag),
        packed_tokens=sum(counts[e] for e in packed),
        split_units=sum(1 for r in leases if r["first_parts"] > 1 and r["part"] == 0),
    )
    predictions = json.loads((engine.artifact.dir / "compile_report.json").read_text())[
        "predictions"
    ]
    route = "uniform" if row["route"] == "natural" else row["route"]
    row["prediction"] = next(
        p for p in predictions if p["route"] == route and p["tokens"] == row["b"]
    )


def profile(engine, data, row, out):
    calls, _, args = bindings(engine, data, 1)
    if row["overhead"]:
        row["trace_us"] = time_calls(calls)
    calls[0]()
    records = engine.read_trace()
    manifest = engine.artifact.manifest
    workers = manifest["kernels"][0]["workers"]
    weights = records["executors"].astype(np.float64)

    def cycles(k):
        return float(np.dot(records[k].astype(np.float64), weights))

    denom = max(1, cycles("cycles") + cycles("idle") + cycles("event"))
    row["wait"] = {
        k: cycles(k) / denom
        for k in ("page_wait", "first_wait", "event", "idle", "dispatch_cycles")
    }
    row["moves"] = int((records["kind"] == NAMES.index("migration")).sum())
    row["changes"] = int((records["kind"] == NAMES.index("mode_change")).sum())
    feeds = records[records["kind"] == NAMES.index("feed")]
    row["pickup_ns"] = pct(feeds["feed_pickup_ns"])
    chain = records[records["kind"] == NAMES.index("chain")]
    row["chain_ns"] = int((chain["t_end"] - chain["t_begin"]).sum())
    row["pages"] = int(chain["pages"].sum())
    if row["case"] != "default":
        return
    for k in ("chain", "combine", "control", "feed"):
        selected = records[records["kind"] == NAMES.index(k)]
        row[k + "_fraction"] = (
            float(np.dot(selected["cycles"].astype(np.float64), selected["executors"])) / denom
        )
    row["service"] = []
    tables = engine.runtime_schedule()["tables"]
    # Trace stores the compiled dispatch code. Read the production visitor
    # to associate codes with the price vector, which follows menu order.
    variants = engine.artifact.schedule["compile"]["variants"]
    emitted = (engine.artifact.dir / "kernel.cu").read_text()
    mapping = {}
    for code, n, states, token in re.findall(
        r"case (\d+):fn.template operator\(\)<(\d+),(\d+)(,true)?>", emitted
    ):
        shape = dict(N=int(n), S=int(states), family="token" if token else "row")
        mapping[int(code)] = variants.index(shape)
    transitions = []
    shared_expert = engine.artifact.schedule["limits"]["experts"]
    for phase, shared in ((0, False), (0, True), (1, False), (1, True)):
        for variant in np.unique(chain["variant"]):
            part = chain[(chain["phase"] == phase) & (chain["variant"] == variant)]
            part = part[(part["expert"] == shared_expert) == shared]
            if not len(part):
                continue
            index = 2 * mapping[int(variant)] + phase
            durations = part["t_end"] - part["t_begin"]
            pages = part["pages"].astype(np.float64)
            price = pages * tables["page_cost"][index] + tables["chain_fixed"][index]
            row["service"].append(
                dict(
                    phase=phase,
                    shared=shared,
                    variant=mapping[int(variant)],
                    pages=int(pages.sum()),
                    ns=int(durations.sum()),
                    count=len(part),
                    page_ns=pct(durations / pages),
                    service_error=pct(price / np.maximum(durations, 1) - 1),
                )
            )
    for sm in range(workers):
        segment = chain[chain["sm"] == sm]
        for warp in np.unique(segment["warp"]):
            part = segment[segment["warp"] == warp]
            transitions.extend((part["t_begin"][1:].astype(float) - part["t_end"][:-1]).tolist())
    row["transition_ns"] = pct(transitions)
    if row["timeline"]:
        summary = trace.summarize(records, manifest)
        origin = int(records["t_begin"].min())
        switches = records[records["kind"] == NAMES.index("mode_change")]
        path = out / "E4" / f"{row['w']}-{row['route']}-{row['b']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                dict(
                    stamp=row["stamp"],
                    by_sm=summary["by_sm"][:workers],
                    duration_ns=summary["duration_ns"],
                    moves=summary["transfers"],
                    changes=[[int(r["sm"]), int(r["t_begin"]) - origin] for r in switches],
                ),
                separators=(",", ":"),
            )
            + "\n"
        )


def abba(engine, calls, base, patch):
    """Measure A (control) and B (case) in both orders on one compiled layout."""
    attempts = []
    for _ in range(2):
        samples = {"control": [], "case": []}
        for key, setting in (
            ("control", base),
            ("case", patch),
            ("case", patch),
            ("control", base),
        ):
            engine.set_runtime_schedule(setting)
            samples[key].append(time_calls(calls * 2, raw=True)["samples_us"])
        pair = {}
        drift = False
        for key, (first, last) in samples.items():
            delta = abs(median(last) / median(first) - 1)
            drift |= delta > 0.03
            p10, mid, p90 = pct(first + last)
            pair[key] = dict(median=mid, p10=p10, p90=p90, rounds=[median(first), median(last)])
        attempts.append(dict(**pair, drift=drift))
        if not drift:
            break
    engine.set_runtime_schedule(patch)
    return attempts


def run(args, w, mode, experiment):
    ds = Dataset(w, args.cache, 919)
    jobs = {}
    for route in ROUTES:
        if (route == "natural") != (mode == "internal"):
            continue
        for b in args.lengths:
            if experiment in ("mixed", "pairs") and (b not in ABLATE or route == "uniform"):
                continue
            jobs[route, b] = ds.job(b, route)[0]
    if not jobs:
        return
    extended = w in ("W1", "W5")
    layers = max(job["layers"] for job in jobs.values()) if extended else 1
    root = args.out / "E2"
    root.mkdir(parents=True, exist_ok=True)
    name = f"{w}-{mode}-{experiment}"
    path = root / f"{name}.jsonl"
    stamp = env.stamp()
    stamp["uuid"] = str(torch.cuda.get_device_properties(0).uuid)
    print(path, flush=True)
    engine = build(ds, mode, experiment, False, layers, args.out)
    schedule = engine.artifact.schedule
    base = engine.runtime_schedule()
    traced = (
        build(ds, mode, experiment, True, 1, args.out)
        if experiment != "no_controller" or extended
        else None
    )
    if traced:
        assert schedule["compile"]["variants"] == traced.artifact.schedule["compile"]["variants"]
    metadata = dict(
        stamp=stamp,
        schedule=schedule,
        resources=[k["resources"] for k in engine.artifact.manifest["kernels"]],
    )
    (root / (name + ".json")).write_text(json.dumps(metadata, separators=(",", ":")) + "\n")
    with path.open("w") as f:
        for case, changes in cases(schedule, experiment):
            if not extended and case not in ("default", "no_controller"):
                continue
            patch = jq.schedule.override(base, changes)
            if experiment == "pairs" and case.startswith("single"):
                single = patch
            engine.set_runtime_schedule(patch)
            if traced:
                traced.set_runtime_schedule(patch)
            for (route, b), job in jobs.items():
                ablate = extended and b in ABLATE and route != "uniform"
                if case not in ("default", "no_controller") and not ablate:
                    continue
                data = load(job["data"])
                row = dict(
                    stamp=stamp,
                    w=w,
                    case=case,
                    b=b,
                    route=route,
                    changes_requested=changes,
                    overhead=ablate and case == "default",
                    timeline=case == "default"
                    and (
                        (w == "W1" and route in ("natural", "hot:8") and b in (1, 64, 1024))
                        or (route == "natural" and b == 64)
                    ),
                )
                calls, log, arguments = bindings(engine, data, job["layers"] if ablate else 1)
                if ablate:
                    ref = single if experiment == "pairs" else base
                    row["attempts"] = abba(engine, calls, ref, patch)
                    row["timing"] = row["attempts"][-1]["case"]
                if row["overhead"]:
                    row["single_us"] = time_calls(calls[:1])
                    row["plan_us"] = time_calls([log])
                if case in ("default", "no_controller"):
                    forecast(engine, arguments, row)
                if ablate or case == "default":
                    observe(engine, arguments, row, args.out)
                    profile(traced, data, row, args.out)
                print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=f, flush=True)
                print(w, case, route, b, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workloads", nargs="+", choices=SPECS, default=list(SPECS))
    parser.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    parser.add_argument("--modes", nargs="+", default=["external", "internal"])
    parser.add_argument(
        "--experiments", nargs="+", default=["default", "no_controller", "mixed", "pairs"]
    )
    args = parser.parse_args()
    if env.git_state()["dirty"]:
        raise RuntimeError("measurement requires a clean worktree")
    env.require_idle(0)
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        for w in args.workloads:
            for mode in args.modes:
                for experiment in args.experiments:
                    if experiment in ("mixed", "pairs") and w not in ("W1", "W5"):
                        continue
                    run(args, w, mode, experiment)
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
