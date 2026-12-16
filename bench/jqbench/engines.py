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
def _compile(
    spec: jq.MoESpec, options: str, trace: bool, device: int, schedule: str
) -> jq.Artifact:
    return jq.compile(
        spec,
        device=device,
        policy_overrides=yaml.safe_load(options),
        trace=trace,
        schedule=yaml.safe_load(schedule),
    )


def jacquard(
    spec: jq.MoESpec,
    mode: str,
    overrides: dict,
    layers: int,
    trace: bool = False,
    *,
    schedule: dict | None = None,
) -> tuple[jq.Engine, torch.cuda.Stream]:
    spec = routed(spec, mode)
    device = torch.cuda.current_device()
    compile_fields = None if schedule is None else {"all": {"compile": schedule.get("compile", {})}}
    artifact = _compile(
        spec, yaml.safe_dump(overrides), trace, device, yaml.safe_dump(compile_fields)
    )
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        engine = jq.Engine(artifact, device=device, num_layers=layers)
        if schedule and schedule.get("runtime"):
            for bucket in spec.buckets:
                engine.set_runtime_schedule(bucket, schedule["runtime"])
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
