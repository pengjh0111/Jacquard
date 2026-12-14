"""Common W1 measurement driver for independently installed release trees."""

import argparse
import os
from functools import partial
from pathlib import Path

import jacquard as jq
import numpy as np
import torch
from checks import assert_close_to_reference, assert_routing_valid
from jacquard import reference
from jqbench import bandwidth, engines, env, latency, routing, sol, timing


def clocks(device: int) -> dict:
    fields = "uuid,clocks.sm,clocks.mem,power.draw,temperature.gpu"
    return dict(zip(fields.split(","), env._query(device, fields)[0], strict=True))


def compare(engine, spec, b: int, dist: str, bw: float, check: bool) -> dict:
    x, valid = engines.inputs(spec, b)
    calls, metrics = [], []
    k = spec.routing.top_k
    error = None
    for layer in range(engine.num_layers):
        if dist == "natural":
            call = partial(engine.forward, layer, x, valid)
            y, ids, w = call()
        else:
            ids = routing.make_ids(dist, b, spec.num_experts, k, layer).cuda()
            w = torch.full(ids.shape, 1 / k, device="cuda")
            call = partial(engine.forward_routed, layer, x, ids, w, valid)
            y = call()
        if check and layer == 0:
            block = jq.JqMoEBlock.random(spec, "cuda", seed=layer)
            if dist == "natural":
                assert_routing_valid(ids, w, x, block.jq_w_router, spec, b)
            ref = reference.moe_experts(x, ids, w, block.jq_w13, block.jq_w2)
            assert_close_to_reference(y, ref, spec.dtype)
            error = float((ref.float() - y.float()).abs().max())
        calls.append(call)
        active = ids.unique().numel()
        weights = 3 * active * spec.hidden * spec.intermediate * x.element_size()
        traffic = 2 * b * spec.hidden * x.element_size()
        if dist == "natural":
            weights += spec.num_experts * spec.hidden * x.element_size()
            traffic += b * k * 8
        metrics.append((active, weights, weights + traffic))
    experts, weights, total = np.mean(metrics, axis=0)
    layers = sol.layer_count(torch.cuda.get_device_properties(x.device).L2_cache_size, weights)
    result = dict(
        bucket=b, routing=dist, layers=layers, active_experts=experts, sol_us=total * 1e6 / bw
    )
    if check:
        result["max_error"] = error
    elif layers == engine.num_layers:
        result.update(timing.time_calls(calls * 2, raw=True))
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", type=int, default=os.getenv("JQ_BENCH_DEVICE", "0"))
    args = p.parse_args()
    data = latency.start(args.device)
    if data["stamp"]["dirty"]:
        p.error("dirty release")
    spec = jq.MoESpec.from_json("specs/qwen3_30b_a3b.json")
    bw = bandwidth.measure(args.device)
    data.update(before=clocks(args.device), bandwidth_Bps=bw, checks=[], rows=[])
    for mode, routes in (("external", ["uniform", "zipf:1.2", "hot:8"]), ("internal", ["natural"])):
        model = engines.routed(spec, mode)
        engine, stream = engines.jacquard(spec, mode, {}, 2)
        with torch.cuda.stream(stream):
            for b in (8, 64):
                data["checks"].append(compare(engine, model, b, routes[0], bw, True))
        for dist in routes:
            for b in spec.buckets:
                with torch.cuda.stream(stream):
                    row = compare(engine, model, b, dist, bw, False)
                if engine.num_layers != row["layers"]:
                    del engine
                    engine, stream = engines.jacquard(spec, mode, {}, row["layers"])
                    with torch.cuda.stream(stream):
                        row = compare(engine, model, b, dist, bw, False)
                assert "samples_us" in row
                data["rows"].append(row)
        del engine
    data["after"] = clocks(args.device)
    latency.write(args.out, data)


if __name__ == "__main__":
    main()
