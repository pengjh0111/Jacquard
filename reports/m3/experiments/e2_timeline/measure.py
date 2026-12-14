"""Trace the first arrivals, completion boundaries and matched producer lead."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import median

import jacquard as jq
import numpy as np
import torch
from jqbench import engines, env, routing


def sample(records: np.ndarray, manifest: dict) -> dict:
    config = manifest["kernels"][0]
    points = {m["name"]: records[records["kind"] == m["id"]] for m in manifest["markers"]}
    first = int(points["x_ready"]["t_begin"].min())
    row = {}
    for name, part in points.items():
        which = max if name in ("last_w13", "last_w2", "combine_done") else min
        row[name] = int(which(part["t_begin"])) - first if len(part) else None

    def key(event):
        return tuple(int(event[k]) for k in ("sm", "line", "seq"))

    ready = {}
    for event in points["h_ready"]:
        time = int(event["t_begin"])
        ready[key(event)] = min(time, ready.get(key(event), time))
    lead = [ready[key(event)] - int(event["t_begin"]) for event in points["first_w2_weight"]]
    row.update(
        paired=len(lead),
        early=sum(t > 0 for t in lead),
        lead_ns=median(lead),
    )
    lines = {
        line["id"]
        for line in config["lines"]
        if line["experts"] == "none" and line["finish"] in ("swiglu", "store_f32")
    }
    if lines:
        codes = [op["id"] for op in config["opcodes"] if op["action"] == "step"]
        shared = records[np.isin(records["kind"], codes) & np.isin(records["line"], list(lines))]
        row["shared_start"] = int(shared["t_begin"].min()) - first
        row["shared_end"] = int(shared["t_end"].max()) - first
        row["shared_in_plan"] = int(
            np.count_nonzero(
                (shared["t_begin"] < points["plan_done"]["t_begin"].min())
                & (shared["t_end"] > first)
            )
        )
    return row


def timeline(name: str) -> dict:
    spec = replace(jq.MoESpec.from_json(Path(f"specs/{name}.json")), buckets=(1,))
    mode = spec.routing.mode.value
    engine, stream = engines.jacquard(spec, mode, {}, 1, trace=True)
    with torch.cuda.stream(stream):
        x, valid = engines.inputs(spec, 1)
        if mode == "external":
            k = spec.routing.top_k
            ids = routing.make_ids("uniform", 1, spec.num_experts, k, 42).cuda()
            weights = torch.full(ids.shape, 1 / k, device="cuda")

        def call():
            if mode == "internal":
                return engine.forward(0, x, valid)
            return engine.forward_routed(0, x, ids, weights, valid)

        for _ in range(5):
            call()
        rows = []
        for _ in range(30):
            call()
            rows.append(sample(engine.read_trace(), engine.artifact.manifest))
    return {
        "spec": name,
        "samples": rows,
        "median": {
            key: median(r[key] for r in rows) if val is not None else None
            for key, val in rows[0].items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_device(args.device)
    env.require_idle(args.device)
    result = {"stamp": env.stamp(), "rows": [timeline(n) for n in ("qwen3_30b_a3b", "shared_ext")]}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
