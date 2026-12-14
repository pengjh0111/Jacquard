"""Time one mechanism at a time. All-same routing forces repeated token blocks."""

import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path

import jacquard as jq
import torch
from jqbench import bandwidth, engines, latency, timing

OPTIONS = {
    "single": {"cluster.size": 1},
    "cluster": {},
    "local": {"cluster.size": 1, "fixup.sigma_cta": 0},
    "remote": {"fixup.sigma_cluster": 0, "fixup.push_max_bytes": 65536},
    "global": {"cluster.size": 1, "fixup.sigma_global": 0},
    "l2": {"prefix.pages": 1},
    "ring": {"prefix.pages": 1, "prefix.ring": True},
    "temporal": {"sharing.order": "temporal"},
}


def same_experts(spec: jq.MoESpec, options: dict) -> list[dict]:
    engine, stream = engines.jacquard(spec, "external", options, 2)
    k = spec.routing.top_k
    rows = []
    with torch.cuda.stream(stream):
        for bucket in spec.buckets:
            x, valid = engines.inputs(spec, bucket)
            ids = torch.arange(k, device="cuda", dtype=torch.int32).expand(bucket, k).contiguous()
            weights = torch.full_like(ids, 1 / k, dtype=torch.float32)
            calls = [
                partial(engine.forward_routed, i, x, ids, weights, valid)
                for i in range(engine.num_layers)
            ]
            rows.append(dict(bucket=bucket, latency_us=timing.time_calls(calls * 2)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = latency.start(args.device)
    spec = jq.MoESpec.from_json(Path("specs/qwen3_30b_a3b.json"))
    large = replace(spec, buckets=(512, 1024))
    bw = bandwidth.measure(args.device)
    result["bandwidth_Bps"] = bw
    result["natural"] = {}
    for name, opts in OPTIONS.items():
        print(name, flush=True)
        shape = large if name == "temporal" else spec
        result["natural"][name] = latency.measure(
            shape, "internal", list(shape.buckets), "natural", opts, bw
        )
    result["all_same"] = {
        order: same_experts(large, {"sharing.order": order}) for order in ("spatial", "temporal")
    }
    latency.write(args.out, result)


if __name__ == "__main__":
    main()
