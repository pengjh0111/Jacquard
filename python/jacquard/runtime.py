"""Resident kernel lifetime, layer bindings and per-engine workspace."""

import torch
from torch import Tensor

from . import _C
from .driver import Artifact
from .packer import pack


class Engine:
    def __init__(self, artifact: Artifact, device: int) -> None:
        if device != artifact.device:
            raise ValueError(f"Engine: device {device}, compiled for {artifact.device}")
        self.device = torch.device("cuda", device)
        self.spec = artifact.spec
        self.layers: dict[int, tuple[Tensor, Tensor]] = {}
        layout = artifact.layout
        with torch.cuda.device(self.device):
            self.workspace = torch.empty(layout["workspace"], dtype=torch.uint8, device=self.device)
            self.clear = self.workspace[: layout["clear_bytes"]]
            self.windows = torch.tensor(
                [self.workspace.data_ptr()], device=self.device, dtype=torch.int64
            )
            self.kernel = _C.Kernel(
                artifact.cubin, layout["sms"], layout["threads"], layout["smem"]
            )
            self.stream = torch.cuda.current_stream(self.device)

    def set_layer(self, layer: int, weights: dict[str, Tensor]) -> None:
        spec = self.spec
        shape = (spec.num_experts, spec.intermediate, spec.hidden)

        def matrix(key: str, size: tuple[int, ...]) -> Tensor:
            w = weights[key]
            if w.dtype != torch.bfloat16 or w.shape != size:
                raise ValueError(f"set_layer: {key} expects bf16 {size}, got {w.dtype} {w.shape}")
            return w.to(self.device).contiguous()

        with torch.cuda.stream(self.stream):
            self.layers[layer] = (
                pack(matrix("gate", shape), matrix("up", shape), 8),
                matrix("down", (shape[0], shape[2], shape[1])),
            )

    def forward(self, layer: int, x: Tensor, topk_ids: Tensor, topk_weights: Tensor) -> Tensor:
        n = x.size(0)
        if not 0 < n <= self.spec.max_tokens:
            raise ValueError(f"forward: tokens {n} outside [1, {self.spec.max_tokens}]")
        for name, t, dtype, width in (
            ("x", x, torch.bfloat16, self.spec.hidden),
            ("topk_ids", topk_ids, torch.int32, self.spec.top_k),
            ("topk_weights", topk_weights, torch.float32, self.spec.top_k),
        ):
            if (
                t.device != self.device
                or t.dtype != dtype
                or t.shape != (n, width)
                or not t.is_contiguous()
            ):
                raise ValueError(
                    f"forward: {name} requires contiguous {dtype} [{n},{width}] on {self.device}"
                )
        first, second = self.layers[layer]
        with torch.cuda.device(self.device):
            if torch.cuda.current_stream() != self.stream:
                raise RuntimeError("forward: use the engine's creation stream")
            y = torch.empty_like(x)
            self.clear.zero_()
            self.kernel.launch(
                self.stream.cuda_stream,
                x.data_ptr(),
                topk_ids.data_ptr(),
                topk_weights.data_ptr(),
                first.data_ptr(),
                second.data_ptr(),
                y.data_ptr(),
                self.windows.data_ptr(),
                n,
            )
            return y
