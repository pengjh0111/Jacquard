"""Layer specifications and the inputs passed to the compiler."""

import json
import re
from dataclasses import asdict, dataclass
from enum import Enum
from importlib.metadata import distribution
from pathlib import Path
from typing import Any

import torch
import yaml


class SpecError(ValueError):
    """A layer, device, or policy value is invalid."""


class DType(str, Enum):
    bf16 = "bf16"
    f16 = "f16"
    f32 = "f32"


class RoutingMode(str, Enum):
    internal = "internal"
    external = "external"


class ScoreFn(str, Enum):
    softmax = "softmax"


class Activation(str, Enum):
    silu_mul = "silu_mul"


@dataclass(frozen=True)
class Routing:
    mode: RoutingMode
    top_k: int
    score: ScoreFn = ScoreFn.softmax
    renorm: bool = False
    logits_dtype: DType = DType.f32


@dataclass(frozen=True)
class SharedExpert:
    intermediate: int


def _positive(name: str, value: object) -> None:
    if type(value) is not int or value < 1:
        raise SpecError(f"MoESpec.{name} must be a positive integer, got {value!r}")


@dataclass(frozen=True)
class MoESpec:
    hidden: int
    intermediate: int
    num_experts: int
    routing: Routing
    dtype: DType
    activation: Activation = Activation.silu_mul
    shared: SharedExpert | None = None
    buckets: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256)

    def validate(self) -> None:
        _positive("hidden", self.hidden)
        _positive("intermediate", self.intermediate)
        _positive("num_experts", self.num_experts)
        if self.shared is not None:
            _positive("shared.intermediate", self.shared.intermediate)
        if self.dtype not in (DType.bf16, DType.f16):
            raise SpecError(f"MoESpec.dtype must be bf16 or f16, got {self.dtype!r}")
        if self.activation != Activation.silu_mul:
            raise SpecError(f"MoESpec.activation must be silu_mul, got {self.activation!r}")
        routing = self.routing
        if routing.mode not in (RoutingMode.internal, RoutingMode.external):
            raise SpecError(f"MoESpec.routing.mode is invalid, got {routing.mode!r}")
        _positive("routing.top_k", routing.top_k)
        if routing.top_k > self.num_experts:
            raise SpecError(
                f"MoESpec.routing.top_k={routing.top_k} exceeds num_experts={self.num_experts}"
            )
        if routing.mode == RoutingMode.internal:
            if routing.logits_dtype not in (self.dtype, DType.f32):
                raise SpecError(
                    f"MoESpec.routing.logits_dtype={routing.logits_dtype!r} "
                    f"must be f32 or dtype={self.dtype!r}"
                )
            if routing.score != ScoreFn.softmax:
                raise SpecError(f"MoESpec.routing.score must be softmax, got {routing.score!r}")
            if type(routing.renorm) is not bool:
                raise SpecError(f"MoESpec.routing.renorm must be bool, got {routing.renorm!r}")
        if not self.buckets:
            raise SpecError(f"MoESpec.buckets must be nonempty, got {self.buckets!r}")
        for bucket in self.buckets:
            _positive("buckets entry", bucket)
        if any(left >= right for left, right in zip(self.buckets, self.buckets[1:], strict=False)):
            raise SpecError(f"MoESpec.buckets must be strictly increasing, got {self.buckets!r}")

    def to_json(self) -> str:
        self.validate()
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(path: str | Path) -> "MoESpec":
        try:
            if isinstance(path, Path) or not path.lstrip().startswith("{"):
                path = Path(path).read_text()
            data = json.loads(path)
            routing = data["routing"]
            routing["mode"] = RoutingMode(routing["mode"])
            if "score" in routing:
                routing["score"] = ScoreFn(routing["score"])
            if "logits_dtype" in routing:
                routing["logits_dtype"] = DType(routing["logits_dtype"])
            data["routing"] = Routing(**routing)
            data["dtype"] = DType(data["dtype"])
            if "activation" in data:
                data["activation"] = Activation(data["activation"])
            if data.get("shared") is not None:
                data["shared"] = SharedExpert(**data["shared"])
            if "buckets" in data:
                data["buckets"] = tuple(data["buckets"])
            spec = MoESpec(**data)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise SpecError(f"MoESpec JSON: {exc}") from exc
        spec.validate()
        return spec


def query_device(index: int, *, target: Path | None = None) -> dict[str, Any]:
    from . import _C

    props = torch.cuda.get_device_properties(index)
    if target is None:
        targets = Path(distribution("jacquard").locate_file("jacquard/targets"))
        choices = [
            path
            for path in targets.glob("*.yaml")
            if yaml.safe_load(path.read_text())["compute_capability"] == [props.major, props.minor]
        ]
        if len(choices) != 1:
            raise SpecError(f"query_device needs one target for CC {props.major}.{props.minor}")
        target = choices[0]
    limit = yaml.safe_load(target.read_text())["cluster"]["max_nonportable"]
    counts = {}
    size = 1
    while size <= min(limit, props.multi_processor_count):
        counts[str(size)] = _C.query_clusters(index, size, props.shared_memory_per_block_optin, 128)
        size *= 2
    return {
        **_C.device_attributes(index),
        "name": props.name,
        "max_active_clusters": counts,
        "compute_capability": [props.major, props.minor],
        "num_sms": props.multi_processor_count,
        "smem_per_block_optin": props.shared_memory_per_block_optin,
        "l2_bytes": props.L2_cache_size,
        "regs_per_sm": props.regs_per_multiprocessor,
    }


def load_policy(path: Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load a policy and replace its existing dotted leaf keys."""
    with path.open() as file:
        data = yaml.safe_load(file)
    for key, value in (overrides or {}).items():
        *parents, leaf = key.split(".")
        section = data
        for parent in parents:
            if not isinstance(section, dict) or parent not in section:
                raise SpecError(f"policy {path}: unknown override {key!r}")
            section = section[parent]
        if not isinstance(section, dict) or leaf not in section or isinstance(section[leaf], dict):
            raise SpecError(f"policy {path}: unknown override {key!r}")
        section[leaf] = value
    return data


def calibration_key(device: dict[str, Any]) -> str:
    name = re.sub("[^a-z0-9]+", "-", device["name"].lower()).strip("-")
    cc = "".join(map(str, device["compute_capability"]))
    sms, mhz = device["num_sms"], device["mem_clock_khz"] // 1000
    return f"{name}-cc{cc}-sm{sms}-mem{mhz}"
