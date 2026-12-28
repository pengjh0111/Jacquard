"""Load, bind, and launch a compiled Jacquard kernel."""

import json
import tempfile
import weakref
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from . import _C
from .driver import Artifact, _run, package_dir
from .frontend import JqMoEBlock
from .packer import pack
from .reference import TORCH_DTYPES
from .spec import DType, SpecError


@torch.library.register_fake("jacquard::moe_forward")
def _fake_forward(
    handle: int, layer: int, hidden: Tensor, valid_tokens: Tensor, top_k: int
) -> tuple[Tensor, Tensor, Tensor]:
    shape = (hidden.shape[0], top_k)
    return (
        torch.empty_like(hidden),
        hidden.new_empty(shape, dtype=torch.int32),
        hidden.new_empty(shape, dtype=torch.float32),
    )


@torch.library.register_fake("jacquard::moe_forward_routed")
def _fake_routed(
    handle: int,
    layer: int,
    hidden: Tensor,
    topk_ids: Tensor,
    topk_weights: Tensor,
    valid_tokens: Tensor,
) -> Tensor:
    return torch.empty_like(hidden)


class DeviceError(RuntimeError):
    """The launched device program reported an error."""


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
        self._schedule = artifact.schedule
        if self._schedule.get("schema") != 9:
            raise SpecError(
                f"Engine: expected schedule schema 9, got {self._schedule.get('schema')}"
            )
        self._top_k = layer["top_k"]
        data = bytearray((artifact.dir / "runtime.bin").read_bytes())
        if len(data) != manifest["runtime_bytes"]:
            raise SpecError("runtime.bin size differs from manifest")
        self._table = torch.frombuffer(data, dtype=torch.uint8).to(self.device)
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
                    *k["interval"],
                )
                for k in manifest["kernels"]
            ],
            manifest["device"]["num_sms"],
            manifest["plan_bytes"],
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
            self._table,
            manifest["workspace"]["buffers"]["generation"][0],
        )

        # Workers can retain captured modules until interpreter shutdown.
        # Finalize while the CUDA runtime and extension are still alive.
        weakref.finalize(self, _C.destroy_engine, self._handle)

    def runtime_schedule(self) -> dict[str, Any]:
        return deepcopy(self._schedule["runtime"])

    def set_runtime_schedule(self, runtime: dict[str, Any]) -> None:
        """Validate and update the device table without moving graph arguments."""
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise SpecError("Engine.set_runtime_schedule: update during capture")
        with tempfile.TemporaryDirectory(prefix="jq-runtime-") as name:
            directory = Path(name)
            path = directory / "schedule.json"
            path.write_text(json.dumps(self._schedule))
            update = directory / "update.json"
            update.write_text(json.dumps({"runtime": runtime}, allow_nan=False))
            _run(
                [
                    str(package_dir() / "bin" / "jq-compile"),
                    "--runtime-only",
                    "--out-dir",
                    name,
                    "--schedule",
                    str(update),
                ]
            )
            resolved = json.loads(path.read_text())
            data = bytearray((directory / "runtime.bin").read_bytes())
            if len(data) != self._table.numel():
                raise SpecError("schedule update changed the device table size")
            # The owner serializes submission. Drain existing readers on
            # all streams and finish the upload before allowing graph replay.
            torch.cuda.synchronize(self.device)
            self._table.copy_(torch.frombuffer(data, dtype=torch.uint8))
            self._schedule = resolved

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
        return torch.ops.jacquard.moe_forward(
            self._handle, layer, hidden, valid_tokens, self._top_k
        )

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

    def observe(
        self,
        layer: int,
        hidden: Tensor,
        valid_tokens: Tensor,
        timestamps: Tensor,
        topk_ids: Tensor | None = None,
        topk_weights: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Write globaltimer samples to a contiguous CUDA int64 tensor of shape [grid, 9]."""
        return _C.observe(
            self._handle, layer, hidden, valid_tokens, timestamps, topk_ids, topk_weights
        )

    def dump_plan(self, tokens: int, routing: dict[str, Any]) -> dict[str, Any]:
        """Run a layer and decode its lease log. Supply hidden, valid_tokens,
        optional layer and, for external routing, topk_ids and topk_weights.
        """
        from .tools.plancheck import decode

        manifest = self.artifact.manifest
        for field in ("publication_capacity", "plan_tokens"):
            if manifest.get(field, 0) <= 0:
                raise SpecError(
                    f"dump_plan requires {field} in the manifest, recompile the artifact"
                )
        x = routing["hidden"]
        if len(x) != tokens:
            raise SpecError(f"expected {tokens} tokens, got {len(x)}")
        valid = routing["valid_tokens"]
        count = int(valid.item())
        if not 0 <= count <= tokens:
            raise SpecError(f"invalid valid_tokens {count} for length {tokens}")
        external = manifest["layer"]["mode"] == "external"
        ids = routing["topk_ids"] if external else x
        weights = routing["topk_weights"] if external else x
        snapshot, output, selected = _C.dump_plan(
            self._handle, routing.get("layer", 0), x, valid, ids, weights
        )
        header = manifest["plan_header_words"]
        size, moves = snapshot.view(torch.int64)[: header : header - 1].tolist()
        if not 0 <= size <= manifest["plan_capacity"]:
            raise DeviceError(f"invalid lease count {size}")
        if not 0 <= moves <= manifest["plan_capacity"]:
            raise DeviceError(f"transfer log overflow at {moves} records")
        used = 8 * (header + size * manifest["lease_words"] + moves * manifest["transfer_words"])
        plan = decode(snapshot[:used].cpu().numpy(), manifest)
        plan["ids"] = selected[:count].tolist()
        plan["output"] = output
        return plan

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
