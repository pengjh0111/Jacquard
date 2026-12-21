"""Measure CUDA graph latency and the compulsory traffic lower bound."""

import argparse
import json
import os
from collections.abc import Callable
from functools import partial
from pathlib import Path
from statistics import mean

import torch
import yaml
from jacquard import MoESpec

from . import bandwidth, baselines, engines, env, routing, sol, timing
from .trace import summarize


def _case(engine, spec, bucket, dist, bandwidth_bps, trace):
    x, valid = engines.inputs(spec, bucket)
    calls, metrics = [], []
    for layer in range(engine.num_layers):
        if dist == "natural":
            call = partial(engine.forward, layer, x, valid)
            ids = call()[1]
        else:
            k = spec.routing.top_k
            ids = routing.make_ids(dist, bucket, spec.num_experts, k, layer).cuda()
            weights = torch.full(ids.shape, 1 / k, dtype=torch.float32, device="cuda")
            call = partial(engine.forward_routed, layer, x, ids, weights, valid)
        calls.append(call)
        splits = (
            next(
                r["splits"]
                for r in engine.artifact.schedule["compile"]["route"]
                if bucket <= r["end"]
            )
            if dist == "natural"
            else 0
        )
        metrics.append(sol.traffic(spec, ids, splits))
    traffic = {key: mean(m[key] for m in metrics) for key in metrics[0]}
    l2 = torch.cuda.get_device_properties(x.device).L2_cache_size
    layers = sol.layer_count(l2, traffic.pop("weight_bytes"))
    if layers != engine.num_layers:
        return layers, None
    latency = timing.time_calls(calls * 2)
    sol_us = traffic["sol_bytes"] * 1e6 / bandwidth_bps
    row = {
        "bucket": bucket,
        "valid": bucket,
        **traffic,
        "latency_us": latency,
        "sol_us": sol_us,
        "ratio": latency["median"] / sol_us,
    }
    if trace:
        calls[0]()
        row["trace"] = summarize(engine.read_trace(), engine.artifact.manifest)
    return layers, row


def measure(
    spec: MoESpec,
    mode: str,
    buckets: list[int],
    dist: str,
    overrides: dict,
    bandwidth_bps: float,
    trace: bool = False,
    fused: Callable | None = None,
    schedule: dict | None = None,
) -> dict:
    spec = engines.routed(spec, mode)
    if (dist == "natural") != (mode == "internal"):
        raise ValueError(f"routing {dist} incompatible with {mode}")

    def make_engine(layers):
        if fused is None:
            return engines.jacquard(spec, mode, overrides, layers, trace, schedule=schedule)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            return baselines.FusedExperts(fused, spec, layers), stream

    layers = 2
    engine, stream = make_engine(layers)
    config = {
        "spec": json.loads(spec.to_json()),
        "mode": mode,
        "routing": dist,
        "overrides": overrides,
        "engine": "jacquard" if fused is None else "vllm",
        "layers": {},
        "trace": trace,
    }
    rows = []
    for bucket in buckets:
        seen = set()
        while True:
            seen.add(layers)
            with torch.cuda.stream(stream):
                layers, row = _case(engine, spec, bucket, dist, bandwidth_bps, trace)
            if row is not None:
                break
            if layers in seen:
                raise ValueError(f"unstable layer count for bucket {bucket}: {seen}")
            del engine
            engine, stream = make_engine(layers)
        config["layers"][str(bucket)] = layers
        rows.append(row)
    return {"config": config, "rows": rows}


def start(device: int) -> dict:
    torch.cuda.set_device(device)
    env.require_idle(device)
    return {"stamp": env.stamp()}


def write(out: Path, result: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--mode", choices=["internal", "external"])
    parser.add_argument("--buckets")
    parser.add_argument("--routing", required=True, action="append")
    parser.add_argument("--engine", choices=["jacquard", "vllm"], default="jacquard")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--device", type=int, default=os.getenv("JQ_BENCH_DEVICE", "0"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = start(args.device)
    spec = MoESpec.from_json(args.spec)
    mode = args.mode or spec.routing.mode.value
    buckets = list(map(int, args.buckets.split(","))) if args.buckets else list(spec.buckets)
    overrides = {}
    for item in args.set:
        key, value = item.split("=", 1)
        scalar = yaml.safe_load(value)
        if isinstance(scalar, (dict, list)):
            parser.error(f"expected scalar override, got {item}")
        overrides[key] = scalar
    fused = None
    if args.engine == "vllm":
        if mode != "external" or args.trace or overrides or spec.shared:
            parser.error(
                "vLLM requires external routing without trace, policy overrides or shared experts"
            )
        baseline = baselines.vllm_fused_experts()
        if baseline is None:
            write(args.out, {**result, "vllm": "not installed"})
            return
        fused, result["vllm"] = baseline
    bw = bandwidth.measure(args.device)
    result["bandwidth_Bps"] = bw
    runs = [
        measure(spec, mode, buckets, dist, overrides, bw, args.trace, fused)
        for dist in args.routing
    ]
    if len(runs) == 1:
        result.update(runs[0])
    else:
        result["config"] = {
            **runs[0]["config"],
            "routing": args.routing,
            "layers": {run["config"]["routing"]: run["config"]["layers"] for run in runs},
        }
        result["rows"] = [
            {"routing": run["config"]["routing"], **row} for run in runs for row in run["rows"]
        ]
    write(args.out, result)


if __name__ == "__main__":
    main()
