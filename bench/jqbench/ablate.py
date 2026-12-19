"""Measure isolated overrides with ordinary graph latency and separate diagnostic calls."""

import argparse
import json
import os
from collections.abc import Iterator
from dataclasses import replace
from functools import partial
from pathlib import Path
from statistics import median

import jacquard as jq
import torch
from jacquard.tools.schedule_report import compare

from . import bandwidth, engines, latency, routing, trace


def cases(grid: dict) -> Iterator[tuple[str, dict]]:
    base = grid.get("base", {})
    if isinstance(base, str):
        base = jq.schedule.load(base)
    if set(base) - {"runtime", "compile"}:
        raise ValueError("expected compile and runtime in base schedule")
    yield "base", base
    for field, values in grid.get("changes", {}).items():
        for value in values:
            yield (
                f"{field}={json.dumps(value)}",
                jq.schedule.override(base, {field: value}),
            )
    for name, changes in grid.get("configs", {}).items():
        yield name, jq.schedule.override(base, changes)


def profile(engine: jq.Engine, spec: jq.MoESpec, b: int, dist: str, reps: int) -> dict:
    x, valid = engines.inputs(spec, b)
    if dist == "natural":
        call = partial(engine.forward, 0, x, valid)
    else:
        k = spec.routing.top_k
        ids = routing.make_ids(dist, b, spec.num_experts, k, 0).cuda()
        weights = torch.full(ids.shape, 1 / k, device="cuda")
        call = partial(engine.forward_routed, 0, x, ids, weights, valid)
    manifest = engine.artifact.manifest
    samples = []
    for _ in range(5):
        call()
    for _ in range(reps):
        call()
        records = engine.read_trace()
        stats = trace.summarize(records, manifest)
        samples.append(
            {
                "tail_fraction": stats["tail_fraction"],
                **{f"{key}_ns": v for key, v in stats["first_ns"].items()},
            }
        )
    args = dict(hidden=x, valid_tokens=valid)
    if dist != "natural":
        args.update(topk_ids=ids, topk_weights=weights)
    forecast = compare(engine.dump_plan(b, args))
    return {
        "maximum_cost": forecast["maximum_cost"],
        "samples": reps,
        **{key: median(row[key] for row in samples if key in row) for key in samples[0]},
    }


def measure(grid: dict, bw: float) -> Iterator[dict]:
    spec = jq.MoESpec.from_json(grid["spec"])
    buckets = grid.get("buckets", list(spec.buckets))
    if grid.get("specialize"):
        spec = replace(spec, buckets=tuple(buckets))
    for name, overrides in cases(grid):
        for dist in grid["routings"]:
            mode = "internal" if dist == "natural" else "external"
            config = dict(case=name, overrides=overrides, routing=dist)
            try:
                result = latency.measure(spec, mode, buckets, dist, {}, bw, schedule=overrides)
                engine, stream = engines.jacquard(spec, mode, {}, 1, trace=True, schedule=overrides)
            except (jq.CompileError, jq.SpecError) as exc:
                for b in buckets:
                    yield dict(config, bucket=b, status="invalid", error=str(exc))
                continue
            with torch.cuda.stream(stream):
                for row in result["rows"]:
                    b = row["bucket"]
                    sample = profile(engine, spec, b, dist, grid.get("trace_calls", 5))
                    yield dict(
                        config,
                        **row,
                        status="ok",
                        trace=sample,
                        layers=result["config"]["layers"][str(b)],
                    )
            del engine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--device", type=int, default=os.getenv("JQ_BENCH_DEVICE", "0"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    meta = latency.start(args.device)
    if meta["stamp"]["dirty"]:
        parser.error("ablation requires a clean tree")
    grid = json.loads(args.grid.read_text())
    rate = bandwidth.measure(args.device)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w") as raw, args.out.with_suffix(".md").open("w") as table:
        print(
            "| Case | Route | B | Median µs | Tail | First chain ns |\n|---|---|---:|---:|---:|---:|",
            file=table,
        )
        for point in measure(grid, rate):
            print(
                json.dumps(
                    dict(meta, bandwidth_Bps=rate, spec=grid["spec"], **point), allow_nan=False
                ),
                file=raw,
                flush=True,
            )
            label = f"| {point['case']} | {point['routing']} | {point['bucket']} |"
            if point["status"] == "invalid":
                print(label, "invalid | | |", file=table)
            else:
                summary = point["trace"]
                print(
                    label,
                    f"{point['latency_us']['median']:.2f} | "
                    f"{summary['tail_fraction']:.2%} | {summary['chain_ns']:.0f} |",
                    file=table,
                )


if __name__ == "__main__":
    main()
