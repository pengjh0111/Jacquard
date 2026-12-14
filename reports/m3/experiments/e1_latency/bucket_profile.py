"""Profile a separate layer-zero invocation for context on slow buckets."""

import argparse
import json
from pathlib import Path

import jacquard as jq
import numpy as np
import torch
from jqbench import engines, env, routing
from jqbench.trace import summarize


def profile(engine: jq.Engine, spec: jq.MoESpec, bucket: int, dist: str) -> dict:
    x, valid = engines.inputs(spec, bucket)
    k = spec.routing.top_k
    if dist == "natural":
        _, ids, _ = engine.forward(0, x, valid)
    else:
        ids = routing.make_ids(dist, bucket, spec.num_experts, k, 0).cuda()
        weights = torch.full(ids.shape, 1 / k, dtype=torch.float32, device="cuda")
        engine.forward_routed(0, x, ids, weights, valid)
    records = engine.read_trace()
    manifest = engine.artifact.manifest
    kernel = manifest["kernels"][spec.buckets.index(bucket)]
    summary = summarize(records, manifest)
    by_kind = {r["kind"]: r for r in kernel["roles"]}
    compute = summary["roles"][by_kind["compute"]["name"]]
    ready = {m["name"]: m["id"] for m in manifest["markers"]}
    steps = [op["id"] for op in kernel["opcodes"] if op["action"] == "step"]
    routed = [line["id"] for line in kernel["lines"] if line["experts"] == "routed"]
    contractions = records[np.isin(records["kind"], steps) & np.isin(records["line"], routed)]
    counts = torch.bincount(ids.long().flatten(), minlength=spec.num_experts).cpu().numpy()
    width = max(kernel["variants"])
    rounds = (counts + width - 1) // width
    chosen = np.searchsorted(kernel["variants"], np.minimum(counts, width))
    evaluated = int(np.dot(rounds, np.take(kernel["variants"], chosen)))
    t0 = int(records[records["kind"] == ready["x_ready"]]["t_begin"].min())
    start = int(contractions["t_begin"].min())
    return {
        "bucket": bucket,
        "routing": dist,
        "first_routed_ns": start - t0,
        "trace_span_ns": summary["span_ns"],
        "imbalance": summary["imbalance"],
        "compute_wait": compute,
        "page_k": kernel["page_k"],
        "depth": kernel["depth"],
        "variants": kernel["variants"],
        "pair_fill": bucket * k / evaluated,
        "max_pairs": int(counts.max()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_device(args.device)
    env.require_idle(args.device)
    result = {"stamp": env.stamp(), "rows": []}
    source = jq.MoESpec.from_json(args.spec)
    for mode, dists in (("internal", ("natural",)), ("external", ("uniform", "zipf:1.2", "hot:8"))):
        spec = engines.routed(source, mode)
        engine, stream = engines.jacquard(spec, mode, {}, 1, trace=True)
        with torch.cuda.stream(stream):
            for dist in dists:
                for bucket in spec.buckets:
                    result["rows"].append(profile(engine, spec, bucket, dist))
    args.out.write_text(json.dumps(result, indent=2) + "\n")
