import os

import jacquard as jq
import pytest
import torch
from jacquard.frontend import export
from jacquard.runtime import weights_from_block

SPECS = {
    "qwen3": jq.MoESpec(
        2048,
        768,
        128,
        jq.Routing(jq.RoutingMode.internal, 8, renorm=True, logits_dtype=jq.DType.bf16),
        jq.DType.bf16,
    ),
    "small_f16": jq.MoESpec(
        704,
        448,
        24,
        jq.Routing(jq.RoutingMode.internal, 4),
        jq.DType.f16,
        buckets=(1, 8, 64),
    ),
    "shared_ext": jq.MoESpec(
        1024,
        256,
        64,
        jq.Routing(jq.RoutingMode.external, 6),
        jq.DType.bf16,
        shared=jq.SharedExpert(512),
        buckets=(1, 16, 128),
    ),
}


@pytest.fixture(scope="session")
def device():
    selected = os.getenv("JQ_TEST_DEVICE", "cuda:0")
    return torch.device(f"cuda:{selected}" if selected.isdecimal() else selected)


@pytest.fixture(scope="session")
def build_engine(device):
    builds = {}

    def build(name, skew=False, *, buckets=None, overrides=None, debug=False, trace=False):
        key = (name, skew, buckets, tuple(sorted((overrides or {}).items())), debug, trace)
        if key in builds:
            return builds[key]
        spec = SPECS[name]
        if buckets is not None:
            from dataclasses import replace

            spec = replace(spec, buckets=buckets)
        block = jq.JqMoEBlock.random(spec, device, seed=13)
        if skew:
            block.jq_w_router[: spec.routing.top_k, 0] = 3
        artifact_key = (name, buckets, key[3], debug, trace)
        if artifact_key not in builds:
            source, options = spec, {}
            if name == "shared_ext":
                source = export(jq.JqMoEBlock.meta(spec))
                options["buckets"] = spec.buckets
            builds[artifact_key] = jq.compile(
                source,
                device=device.index,
                policy_overrides=overrides,
                debug=debug,
                trace=trace,
                **options,
            )
        engine = jq.Engine(builds[artifact_key], device=device.index)
        engine.set_layer(0, weights_from_block(block, engine.artifact.manifest))
        builds[key] = engine, block
        return engine, block

    yield build
    builds.clear()
