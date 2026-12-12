from dataclasses import replace
from functools import cache

import jacquard as jq
import torch
import yaml
from jacquard.reference import TORCH_DTYPES
from jacquard.runtime import weights_from_block


def routed(spec: jq.MoESpec, mode: str) -> jq.MoESpec:
    if mode == "external":
        return replace(spec, routing=jq.Routing(jq.RoutingMode.external, spec.routing.top_k))
    if spec.routing.mode != jq.RoutingMode.internal:
        raise ValueError("internal routing requires an internal specification")
    return spec


@cache
def _compile(spec: jq.MoESpec, options: str, trace: bool, device: int) -> jq.Artifact:
    return jq.compile(spec, device=device, policy_overrides=yaml.safe_load(options), trace=trace)


def jacquard(
    spec: jq.MoESpec, mode: str, overrides: dict, layers: int, trace: bool = False
) -> tuple[jq.Engine, torch.cuda.Stream]:
    spec = routed(spec, mode)
    device = torch.cuda.current_device()
    artifact = _compile(spec, yaml.safe_dump(overrides), trace, device)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        engine = jq.Engine(artifact, device=device, num_layers=layers)
        for i in range(layers):
            block = jq.JqMoEBlock.random(spec, device="cuda", seed=i)
            engine.set_layer(i, weights_from_block(block, artifact.manifest))
    return engine, stream


def inputs(spec: jq.MoESpec, bucket: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(42)
    return (
        torch.randn(
            (bucket, spec.hidden),
            generator=gen,
            device="cuda",
            dtype=TORCH_DTYPES[spec.dtype],
        ),
        torch.tensor(bucket, device="cuda", dtype=torch.int32),
    )
