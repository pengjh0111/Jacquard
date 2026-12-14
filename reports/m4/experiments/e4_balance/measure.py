"""Measure compute command interval unions, including waits, across the grid."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import median

import jacquard as jq
import torch
from jqbench import engines, latency, routing, trace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = latency.start(args.device)
    spec = replace(jq.MoESpec.from_json(Path("specs/qwen3_30b_a3b.json")), buckets=(1, 16))
    cuts = {f"fixup.sigma_{scope}": 0 for scope in ("cta", "cluster", "global")}
    cuts["fixup.push_max_bytes"] = 65536
    result["rows"] = []
    for name, opts in (("aligned", {}), ("cuts", cuts)):
        for dist in ("uniform", "natural"):
            mode = "internal" if dist == "natural" else "external"
            engine, stream = engines.jacquard(spec, mode, opts, 1, trace=True)
            with torch.cuda.stream(stream):
                for bucket in spec.buckets:
                    x, valid = engines.inputs(spec, bucket)
                    k = spec.routing.top_k
                    if mode == "external":
                        ids = routing.make_ids(dist, bucket, spec.num_experts, k, 0).cuda()
                        weights = torch.full_like(ids, 1 / k, dtype=torch.float32)
                    samples = []
                    for _ in range(20):
                        if mode == "internal":
                            engine.forward(0, x, valid)
                        else:
                            engine.forward_routed(0, x, ids, weights, valid)
                        samples.append(
                            trace.summarize(engine.read_trace(), engine.artifact.manifest)
                        )
                    result["rows"].append(
                        dict(
                            case=name,
                            overrides=opts,
                            routing=dist,
                            bucket=bucket,
                            median=median(s["imbalance"] for s in samples),
                            samples=samples,
                        )
                    )
    latency.write(args.out, result)


if __name__ == "__main__":
    main()
