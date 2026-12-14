"""Replay the M3-D42 boundary using actual FP32 partial logits."""

import argparse
import os
from dataclasses import replace
from pathlib import Path

import jacquard as jq
import torch
from jacquard import _C, reference
from jacquard.runtime import weights_from_block
from jqbench import latency
from test_moe_layer import inputs

p = argparse.ArgumentParser()
p.add_argument("--out", required=True, type=Path)
args = p.parse_args()
device = int(os.getenv("JQ_BENCH_DEVICE", "0"))
data = latency.start(device)
if data["stamp"]["dirty"]:
    p.error("use a clean revision")
data["rows"] = []
spec = replace(jq.MoESpec.from_json("specs/qwen3_30b_a3b.json"), buckets=(1024,))
block = jq.JqMoEBlock.random(spec, "cuda", seed=13)
block.jq_w_router[: spec.routing.top_k, 0] = 3
for panels in (1, 2, 4):
    splits = spec.hidden // (panels * 64)
    artifact = jq.compile(
        spec,
        device=device,
        policy_overrides={"ring.page_k": [64], "prologue.router.splits": splits},
    )
    engine = jq.Engine(artifact, device=device)
    engine.set_layer(0, weights_from_block(block, artifact.manifest))
    region = artifact.manifest["workspace"]["buffers"]["logits"]
    for valid in (1000, 1024):
        x, count = inputs(block, valid, "cuda", skew=True)
        _, ids, w = engine.forward(0, x, count)
        partials = (
            _C.read_trace(engine._handle, *region).view(torch.float32).reshape(splits, 1024, -1)
        )
        total = torch.zeros_like(partials[0])
        for part in partials:
            total.add_(part)
        actual = total[954, 6].bfloat16()
        exact = reference.router_logits(x, block.jq_w_router, spec.routing.logits_dtype)[
            954, 6
        ].cpu()
        sets, weights = reference.router_validity(
            ids[:valid],
            w[:valid],
            x[:valid],
            block.jq_w_router,
            spec.routing.logits_dtype,
            spec.routing.renorm,
            splits=splits,
        )
        data["rows"].append(
            dict(
                valid=valid,
                panels=panels,
                token=954,
                expert=6,
                device_logit=float(actual),
                exact_rounded=float(exact),
                ulps=abs(int(actual.view(torch.int16)) - int(exact.view(torch.int16))),
                set_valid=bool(sets[954]),
                weights_valid=bool(weights[954]),
                invalid_tokens=int((~(sets & weights)).sum()),
            )
        )
latency.write(args.out, data)
