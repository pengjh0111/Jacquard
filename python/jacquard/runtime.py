"""Load, bind, and launch a compiled Jacquard kernel."""

from bisect import bisect_left
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor

from . import _C
from .driver import Artifact
from .frontend import JqMoEBlock
from .packer import pack
from .reference import TORCH_DTYPES
from .spec import DType, SpecError


class DeviceError(RuntimeError):
    """The launched device program reported an error."""


def bucket_for(tokens: int, buckets: Sequence[int]) -> int:
    index = bisect_left(buckets, tokens)
    if tokens < 0 or index == len(buckets):
        raise SpecError(f"no compiled bucket for {tokens} tokens in {tuple(buckets)}")
    return buckets[index]


def weights_from_block(block: JqMoEBlock, manifest: dict[str, Any]) -> dict[str, Tensor]:
    state = block.state_dict()
    return {entry["name"]: state[entry["param"]] for entry in manifest["weights"]}


class Engine:
    """Serialize calls and graph replays with stream order or events.

    Each launch shares the engine workspace and clears its counters on completion.
    """

    def __init__(self, artifact: Artifact, device: int = 0, num_layers: int = 1):
        self.artifact = artifact
        self.device = torch.device("cuda", device)
        self.num_layers = num_layers
        manifest = artifact.manifest
        layer = manifest["layer"]
        self._handle = _C.create_engine(
            (artifact.dir / manifest["cubin"]).read_bytes(),
            [
                (
                    k["name"],
                    k["grid"],
                    k["threads"],
                    k["smem_bytes"],
                    k["pdl"],
                    k["cluster"],
                    k["nonportable"],
                )
                for k in manifest["kernels"]
            ],
            manifest["device"]["num_sms"],
            manifest["buckets"],
            manifest["workspace"]["bytes"],
            manifest["activation_maps"],
            len(manifest["weights"]),
            layer["hidden"],
            layer["top_k"],
            TORCH_DTYPES[DType(layer["dtype"])],
            layer["mode"] == "external",
            manifest["debug"],
            num_layers,
            device,
            manifest["device"]["compute_capability"],
        )

    def __del__(self):
        handle = getattr(self, "_handle", None)
        if handle is not None:
            _C.destroy_engine(handle)

    def set_layer(self, layer: int, weights: dict[str, Tensor]) -> None:
        manifest = self.artifact.manifest
        expected = {entry["name"] for entry in manifest["weights"]}
        if not 0 <= layer < self.num_layers or weights.keys() != expected:
            raise SpecError(
                f"Engine.set_layer index {layer}, expected [0, {self.num_layers}) and weights "
                f"{sorted(expected)}, got {sorted(weights)}"
            )
        packed = [
            (
                pack(
                    entry | {"dtype": manifest["layer"]["dtype"]},
                    weights[entry["name"]],
                    self.device,
                ),
                entry["tma"]["box"],
            )
            for entry in manifest["weights"]
        ]
        for index, (tensor, box) in enumerate(packed):
            _C.set_layer_weight(self._handle, layer, index, tensor, *box)

    def forward(
        self, layer: int, hidden: Tensor, valid_tokens: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        return torch.ops.jacquard.moe_forward(self._handle, layer, hidden, valid_tokens)

    def forward_routed(
        self,
        layer: int,
        hidden: Tensor,
        topk_ids: Tensor,
        topk_weights: Tensor,
        valid_tokens: Tensor,
    ) -> Tensor:
        return torch.ops.jacquard.moe_forward_routed(
            self._handle, layer, hidden, topk_ids, topk_weights, valid_tokens
        )

    def synchronize(self) -> None:
        try:
            torch.cuda.synchronize(self.device)
        except RuntimeError as exc:
            record = _C.read_debug(self._handle)
            if record is None:
                raise DeviceError(str(exc)) from exc
            labels = {
                op["name"]
                for kernel in self.artifact.manifest["kernels"]
                for op in kernel["opcodes"]
                if op["id"] == record["task_kind"]
            }
            record["opcode"] = sorted(labels)
            details = ", ".join(f"{key}={value}" for key, value in record.items())
            raise DeviceError(f"Jacquard device failure ({details})") from exc

    def read_trace(self) -> np.ndarray:
        from .tools.trace import decode_records

        manifest = self.artifact.manifest
        region = manifest["workspace"]["trace"]
        if region is None:
            raise DeviceError("Engine.read_trace requires a trace artifact")
        buf = _C.read_trace(self._handle, *region).numpy()
        return decode_records(buf, manifest)
