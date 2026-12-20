"""Measure ordinary graphs, device log overhead and independent instrumented executions."""

import argparse
import json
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

ABLATE = [1, 4, 16, 64, 256, 1024]
ROUTES = ("natural", "uniform", "zipf:1.2", "hot:8")
WAITS = ("weight", "activation", "event", "idle")


def cases(controllers, full):
    # A2 and A3 restore the default migration policy, including its suffix.
    # F masks allow the opening and reserve independent workers for transfers.
    fixed = [211, 4, 8, 8] + [33] * 8
    stream = dict(strategy="stream", mode="compute")
    if controllers:
        yield "A4", {}
        if full:
            yield "F4", dict(capability_masks=fixed)
            yield "A2", stream
            yield "A3", dict(mode="compute")
            yield "no_strategy", dict(strategy="stream")
            yield "no_migration", dict(migrate=False)
    else:
        yield "no_controller", {}
        if full:
            yield "A1", stream
            yield "F1", dict(**stream, capability_masks=fixed)


def load(path):
    return torch.load(path, map_location="cuda", weights_only=True, mmap=True)


def build(dataset, internal, controllers, trace_build, layers):
    options = {"capabilities.controllers": controllers}
    if trace_build:
        options["capabilities.trace_records"] = 32768 if dataset.key == "W4" else 16384
    spec = engines.routed(dataset.spec, "internal" if internal else "external")
    a = jq.compile(spec, trace=trace_build, policy_overrides=options)
    engine = jq.Engine(a, num_layers=layers)
    for i in range(layers):
        state = load(dataset.state(i))
        engine.set_layer(
            i, {w["name"]: state[w["param"]] for w in a.manifest["weights"]}
        )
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
        jq._C.dump_plan,
        engine._handle,
        0,
        x,
        valid,
        data.get("ids", x),
        data.get("weights", x),
    )
    return calls, log, args


def waits(records):
    weights = records["executors"].astype(np.float64)

    def cycles(k):
        return float(np.dot(records[k].astype(np.float64), weights))

    denom = cycles("cycles") + cycles("idle") + cycles("event")
    return {k: cycles(k) / max(1, denom) for k in (*WAITS, "dispatch_cycles")}


def timeline(records, summary, workers):
    start = int(records["t_begin"].min())
    nbin = 128
    width = summary["duration_ns"] / nbin
    # Allocate each item's executor-time to the bin containing its midpoint.
    kinds = records["kind"]
    active = records[(kinds < 8) & (records["sm"] < workers)]
    middle = ((active["t_begin"] - start) + (active["t_end"] - start)) * 0.5
    bins = np.minimum(nbin - 1, (middle / width).astype(int))
    grid = np.zeros((workers, nbin, 12))
    tuples = active["sm"], bins
    cycles = active["cycles"].astype(float)
    w = active["executors"]
    np.add.at(
        grid,
        (*tuples, active["kind"]),
        np.maximum(0, cycles - active["weight"] - active["activation"]) * w,
    )
    for i, name in enumerate(WAITS):
        np.add.at(grid, (*tuples, i + 8), active[name].astype(float) * w)
    labels = np.where(grid.sum(axis=2) > 0, 1 + grid.argmax(axis=2), 0)
    events = [
        [int(r["sm"]), int(r["kind"]), int(r["t_begin"]) - start, int(r["page"])]
        for r in records[kinds >= 14]
    ]
    return dict(
        width_ns=width,
        by_sm=summary["by_sm"][:workers],
        events=events,
        labels=labels.tolist(),
    )


def percentiles(x):
    return np.percentile(x, [10, 50, 90]).tolist() if len(x) else []


def profile(engine, data, row, out):
    calls, _, args = bindings(engine, data, 1)
    if row["overhead"]:
        row["trace_us"] = time_calls(calls)
    if row["case"] == "A4":
        plan = engine.dump_plan(row["b"], args)
        logged = engine.read_trace()
        # Logged trace coordinates and projection IDs come from the same call.
        chain = logged[logged["kind"] == NAMES.index("chain")]
        matrix = np.array([r["projection"] for r in plan["leases"]])[chain["lease"]]
        tables = engine.runtime_schedule()["tables"]
        errors = {}
        for p, name in enumerate(("w13", "w2")):
            part = chain[matrix == p]
            actual = part["t_end"] - part["t_begin"]
            price = (
                part["pages"].astype(float) * tables["page_cost"][p]
                + tables["chain_fixed"][p]
            )
            errors[name] = percentiles(price / np.maximum(actual, 1) - 1)
        row["chain_errors"] = errors
        row["tables"] = {
            k: tables[k] for k in ("page_cost", "chain_fixed", "merge_cost")
        }
        row["slots"] = engine.artifact.schedule["compile"]["modes"][0]["slots"]
        row["dispatch_prediction"] = json.loads(
            (engine.artifact.dir / "compile_report.json").read_text()
        )["entries"][0]["dispatch_cycles"]
    # The trace used for tail and wait measurements omits the lease log.
    calls[0]()
    records = engine.read_trace()
    manifest = engine.artifact.manifest
    summary = trace.summarize(records, manifest)
    # The E3 comparison bounds possible overlap with independent tasks.
    # Idle cycles are accumulated at the next successful selection or exit.
    group = records[(records["executors"] == 4) & (records["kind"] >= 2)]
    row["group_idle_cycles"] = int(group["idle"].astype(np.uint64).sum())
    workers = manifest["kernels"][0]["workers"]
    by_kind = {}
    for i, k in enumerate(NAMES[:8]):
        r = records[records["kind"] == i]
        if not len(r):
            continue
        elapsed = r["t_end"] - r["t_begin"]
        by_kind[k] = dict(
            count=len(r),
            ns=percentiles(elapsed),
            dispatch=percentiles(r["dispatch_cycles"]),
            executor_ns=int((elapsed * r["executors"]).sum()),
        )
    row.update(
        duration_ns=summary["duration_ns"],
        tail_ns=summary["tail_ns"],
        first=summary["first_ns"],
        items=by_kind,
        wait=waits(records),
        moves=sum(t["kind"] == "migration" for t in summary["transfers"]),
        switches=int((records["kind"] == NAMES.index("mode_change")).sum()),
    )
    if (
        row["case"] == "A4"
        and row["w"] == "W1"
        and row["route"] in ("natural", "hot:8")
        and row["b"] in (1, 64, 1024)
    ):
        path = out / "E4" / f"{row['route']}-{row['b']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                dict(stamp=row["stamp"], **timeline(records, summary, workers)),
                separators=(",", ":"),
            )
            + "\n"
        )


def forecast(engine, data, row):
    calls, log, args = bindings(engine, data, 1)
    if row["overhead"]:
        row["single_us"] = time_calls(calls)
        row["plan_us"] = time_calls([log])
    plan = engine.dump_plan(row["b"], args)
    stats = compare(plan)
    work = stats["workers"]
    actual = [w["finish_ns"] for w in work]
    predicted = [w["initial_cost"] for w in work]
    errors = [
        p / a - 1 for p, a in zip(predicted, actual, strict=True) if a > 0 and p > 0
    ]
    delays = [
        r["issue_ns"] - r["transfer_ns"]
        for r in plan["leases"]
        if r["transfer_kind"] == 1
    ]
    row.update(
        worker_error=percentiles(errors),
        observed_ns=actual,
        predicted_ns=predicted,
        plan_tail_ns=max(actual) - median(actual),
        plan_migrations=stats["migrations"],
        transfer_to_issue_ns=percentiles(delays),
        plan_changes=len(plan["mode_changes"]),
        plan_grants=stats["grants"],
        leases=len(plan["leases"]),
    )
    if row["case"] == "A4":
        candidates = json.loads(
            (engine.artifact.dir / "compile_report.json").read_text()
        )["predictions"]
        route = "uniform" if row["route"] == "natural" else row["route"]
        row["prediction"] = next(
            p for p in candidates if p["route"] == route and p["tokens"] == row["b"]
        )


def run(args, w, internal, controllers):
    dataset = Dataset(w, args.cache, 919)
    jobs = {}
    for route in ROUTES:
        if (route == "natural") != internal:
            continue
        for b in args.lengths:
            jobs[route, b] = dataset.job(b, route)[0]
    coarse = w in ("W1", "W5")
    layers = max(job["layers"] for job in jobs.values()) if coarse else 1
    path = (
        args.out
        / "E2"
        / f"{w}-{'internal' if internal else 'external'}-{controllers}.jsonl"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = env.stamp()
    if stamp["dirty"]:
        raise RuntimeError("measurement requires a clean worktree")
    print(path, flush=True)
    with path.open("w") as f:
        engine = build(dataset, internal, controllers, False, layers)
        base = engine.runtime_schedule()
        traced = build(dataset, internal, controllers, True, 1)
        for case, overrides in cases(controllers, coarse):
            patch = jq.schedule.override(
                base, {f"ablation.{k}": v for k, v in overrides.items()}
            )
            engine.set_runtime_schedule(patch)
            traced.set_runtime_schedule(patch)
            for (route, b), job in jobs.items():
                ablate = coarse and b in ABLATE and route != "uniform"
                if case not in ("A4", "no_controller") and not ablate:
                    continue
                data = load(job["data"])
                row = dict(
                    stamp=stamp,
                    w=w,
                    case=case,
                    b=b,
                    route=route,
                    overhead=ablate and case == "A4",
                )
                if ablate:
                    calls, _, _ = bindings(engine, data, job["layers"])
                    row["timing"] = time_calls(calls * 2)
                if case in ("A4", "no_controller"):
                    forecast(engine, data, row)
                if ablate or case == "A4":
                    profile(traced, data, row, args.out)
                print(
                    json.dumps(row, separators=(",", ":"), allow_nan=False),
                    file=f,
                    flush=True,
                )
                print(w, case, route, b, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workloads", nargs="+", choices=SPECS, default=list(SPECS))
    p.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["internal", "external"],
        default=["external", "internal"],
    )
    p.add_argument("--controllers", nargs="+", type=int, choices=[0, 1], default=[1, 0])
    args = p.parse_args()
    env.require_idle(0)
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        for w in args.workloads:
            for mode in args.modes:
                for controllers in args.controllers:
                    run(args, w, mode == "internal", controllers)
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
