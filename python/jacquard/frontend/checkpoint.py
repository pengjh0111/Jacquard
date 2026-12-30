"""Inspect only safetensors metadata until the caller selects a rank."""

import json
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor

from ..spec import DType, Encoding, MoESpec, ScalarExpr
from .families import glm4_moe, qwen3_moe

FAMILIES = {"qwen3_moe": qwen3_moe, "glm4_moe": glm4_moe}


def from_checkpoint(
    path: str | Path, layer: int, ranks: int, *, max_tokens: int = 8192
) -> tuple[MoESpec, Callable[..., dict[str, Tensor]]]:
    root = Path(path)
    config = json.loads((root / "config.json").read_text())
    family = FAMILIES.get(config["model_type"])
    if family is None or config["hidden_act"] != "silu":
        raise ValueError(
            f"{root}: unsupported family or activation "
            f"{config['model_type']} {config.get('hidden_act')}"
        )
    if not config.get("first_k_dense_replace", 0) <= layer < config["num_hidden_layers"]:
        raise ValueError(f"{root}: layer {layer} is not an MoE layer")
    if ranks < 1:
        raise ValueError(f"checkpoint: ranks={ranks}")
    hidden, mid, experts = (
        config["hidden_size"],
        config["moe_intermediate_size"],
        config[family.experts_key],
    )
    shared = (config.get("n_shared_experts") or 0) * mid or None
    if "quantization_config" in config:
        weight, act = family.encodings(config)
    else:
        weight = act = Encoding(DType.bf16)
    spec = MoESpec(
        hidden,
        mid,
        experts,
        config["num_experts_per_tok"],
        ScalarExpr.trace(family.activation),
        weight,
        act,
        shared,
        ranks,
        tuple((i * ranks // experts,) for i in range(experts)),
        max_tokens,
    )
    index = root / "model.safetensors.index.json"
    headers = {}

    def read_header(name: str) -> dict:
        if name not in headers:
            with (root / name).open("rb") as f:
                n = int.from_bytes(f.read(8), "little")
                if not 0 < n <= 100_000_000:
                    raise ValueError(f"{name}: invalid safetensors header length {n}")
                headers[name] = json.loads(f.read(n))
        return headers[name]

    mapping = (
        json.loads(index.read_text())["weight_map"]
        if index.exists()
        else {key: p.name for p in root.glob("*.safetensors") for key in read_header(p.name)}
    )
    entries = []
    for expert in range(experts + int(shared is not None)):
        is_shared = expert == experts
        prefix = f"model.layers.{layer}.mlp." + (
            "shared_experts" if is_shared else f"experts.{expert}"
        )
        size = shared if is_shared else mid
        for proj, logical, shape in zip(
            family.projections,
            ("gate", "up", "down"),
            ((size, hidden), (size, hidden), (hidden, size)),
            strict=True,
        ):
            fields = [("weight", shape, "F8_E4M3" if weight.scale else "BF16")]
            if weight.scale:
                scale_shape = tuple(
                    (n + d - 1) // d for n, d in zip(shape, weight.scale, strict=True)
                )
                fields.append((family.scale_suffix, scale_shape, "F32"))
            for suffix, dims, dtype in fields:
                key = f"{prefix}.{proj}.{suffix}"
                if key not in mapping:
                    raise ValueError(f"{root}: missing tensor {key}")
                name = mapping[key]
                meta = read_header(name).get(key, {})
                if meta.get("dtype") != dtype or meta.get("shape") != list(dims):
                    raise ValueError(f"{name}: {key} expected {dtype} {dims}, got {meta}")
                out = (
                    ("shared_" if is_shared else "")
                    + logical
                    + ("_scale" if suffix != "weight" else "")
                )
                entries.append((expert, out, name, key))

    def load(rank: int) -> dict[str, Tensor]:
        if not 0 <= rank < spec.ranks:
            raise ValueError(f"checkpoint: invalid rank {rank}")
        with ExitStack() as stack:
            opened = {}
            values: dict[str, list[Tensor]] = {}
            for expert, out, name, key in entries:
                if expert < experts and rank not in spec.placement[expert]:
                    continue
                if name not in opened:
                    opened[name] = stack.enter_context(
                        safe_open(root / name, framework="pt", device="cpu")
                    )
                values.setdefault(out, []).append(opened[name].get_tensor(key))
            result = {}
            for prefix, stem in [("", "")] + ([("shared_", "s")] if shared else []):
                for suffix in ("", "_scale") if weight.scale else ("",):

                    def tensor(key: str, prefix: str = prefix, suffix: str = suffix) -> Tensor:
                        return torch.stack(values[prefix + key + suffix])

                    result[stem + "w13" + suffix] = torch.cat([tensor("gate"), tensor("up")], dim=1)
                    result[stem + "w2" + suffix] = tensor("down")
            return result

    return spec, load
