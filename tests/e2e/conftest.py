import os
from pathlib import Path

import jacquard as jq
import pytest
import torch
from jacquard.frontend import export
from jacquard.runtime import weights_from_block

SPEC_DIR = Path(__file__).resolve().parents[2] / "specs"
SPECS = {
    name: jq.MoESpec.from_json(SPEC_DIR / f"{filename}.json")
    for name, filename in (
        ("qwen3", "qwen3_30b_a3b"),
        ("small_f16", "small_f16"),
        ("synthetic", "synthetic"),
        ("shared_ext", "shared_ext"),
    )
}


@pytest.fixture(scope="session")
def device():
    selected = os.getenv("JQ_TEST_DEVICE", "cuda:0")
    return torch.device(f"cuda:{selected}" if selected.isdecimal() else selected)


@pytest.fixture(scope="session")
def build_engine(device):
    artifacts = {}
    last = {}

    def build(name, skew=False, *, buckets=None, overrides=None, debug=False, trace=False):
        key = (name, skew, buckets, tuple(sorted((overrides or {}).items())), debug, trace)
        if key in last:
            return last[key]
        # Keep compiled artifacts, but release the previous layer before packing a new one.
        last.clear()
        spec = SPECS[name]
        if buckets is not None:
            from dataclasses import replace

            spec = replace(spec, buckets=buckets)
        block = jq.JqMoEBlock.random(spec, device, seed=13)
        if skew:
            block.jq_w_router[: spec.routing.top_k, 0] = 3
        artifact_key = (name, buckets, key[3], debug, trace)
        if artifact_key not in artifacts:
            source, options = spec, {}
            if name == "shared_ext":
                source = export(jq.JqMoEBlock.meta(spec))
                options["buckets"] = spec.buckets
            artifacts[artifact_key] = jq.compile(
                source,
                device=device.index,
                policy_overrides=overrides,
                debug=debug,
                trace=trace,
                **options,
            )
            if not (overrides or debug or trace or buckets):
                for kernel in artifacts[artifact_key].manifest["kernels"]:
                    usage = kernel["resources"]
                    assert usage["spill_store_bytes"] == usage["spill_load_bytes"] == 0, (
                        name,
                        kernel["bucket"],
                        usage,
                    )
        engine = jq.Engine(artifacts[artifact_key], device=device.index)
        engine.set_layer(0, weights_from_block(block, engine.artifact.manifest))
        last[key] = engine, block
        return engine, block

    yield build
    last.clear()
    artifacts.clear()
