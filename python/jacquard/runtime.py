"""Bind tensors and CUDA tensor maps using the compiled parameter layout."""

import struct

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed import _symmetric_memory as symm

from . import _C
from .driver import Artifact
from .packer import pack


class Engine:
    def __init__(self, artifact: Artifact, group: dist.ProcessGroup | None = None) -> None:
        self.device = torch.device("cuda", artifact.device)
        self.layout = layout = artifact.layout
        self.layers: dict[int, tuple[bytearray, dict[int, Tensor]]] = {}
        ranks = group.size() if group is not None else 1
        if ranks != layout["ranks"]:
            raise ValueError(f"Engine: group size {ranks}, compiled for {layout['ranks']} ranks")
        self.rank = group.rank() if group is not None else 0
        self.round = 0
        with torch.cuda.device(self.device):
            self.local = torch.empty(layout["workspace"], dtype=torch.uint8, device=self.device)
            if group is None:
                self.window = torch.zeros(layout["window"], dtype=torch.uint8, device=self.device)
                pointers = [self.window.data_ptr()]
            else:
                self.window = symm.empty(layout["window"], dtype=torch.uint8, device=self.device)
                self._handle = symm.rendezvous(self.window, group=group)
                pointers = self._handle.buffer_ptrs
                self.window.zero_()
                # No peer may publish its first epoch until all window clears have completed.
                torch.cuda.synchronize(self.device)
                dist.barrier(group=group)
            self.windows = torch.tensor(pointers, device=self.device, dtype=torch.int64)
            self.stream = torch.cuda.current_stream(self.device)
            self.kernel = _C.Kernel(
                artifact.cubin, layout["sms"], layout["threads"], layout["smem"]
            )
        self.params = layout["params"]
        self.inputs = sorted(
            (p for p in self.params if p["source"] == "input"), key=lambda p: p["index"]
        )
        self.output = next(p for p in self.params if p["source"] == "output")

    def _map(self, args: bytearray, p: dict, ptr: int, height: int) -> None:
        data = _C.tensor_map(ptr, p["bits"], p["columns"], height, p["stride"], p["rows"])
        start = p["offset"]
        args[start : start + len(data)] = data

    def set_layer(self, layer: int, weights: dict[str, Tensor]) -> None:
        args = bytearray(self.layout["arg_bytes"])
        bound = {}
        with torch.cuda.stream(self.stream):
            for i, p in enumerate(self.params):
                kind = p["source"]
                if kind in ("weight", "scale"):
                    w = weights[p["key"]]
                    parent = p if kind == "weight" else self.params[p["parent"]]
                    n = self.layout["owners"].count(self.rank) if parent["expert"] else 1
                    h, k = parent["height"], parent["columns"]
                    dtype = torch.bfloat16 if parent["bits"] == 16 else torch.float8_e4m3fn
                    if kind == "scale":
                        h, k = (h + p["rows"] - 1) // p["rows"], (k + p["cols"] - 1) // p["cols"]
                        dtype = torch.float32
                    if w.dtype != dtype or w.shape != (n, h, k):
                        raise ValueError(
                            f"set_layer: {p['key']} expected {dtype} {(n, h, k)}, "
                            f"got {w.dtype} {w.shape}"
                        )
                    w = w.to(self.device).contiguous()
                    if p.get("pack"):
                        w = pack(*w.chunk(2, dim=1), p["pack"])
                    bound[i] = w
                    struct.pack_into("Q", args, p["offset"], w.data_ptr())
                elif kind == "tma":
                    j = p["parent"]
                    if j < 0:
                        base = self.local if p["base"] == "local" else self.window
                        self._map(args, p, base.data_ptr() + p["address"], p["height"])
                    elif j in bound:
                        self._map(args, p, bound[j].data_ptr(), bound[j].size(0) * bound[j].size(1))
                elif kind in ("local", "window", "windows"):
                    struct.pack_into("Q", args, p["offset"], getattr(self, kind).data_ptr())
                elif kind == "rank":
                    struct.pack_into("I", args, p["offset"], self.rank)
        self.layers[layer] = args, bound

    def forward(self, layer: int, x: Tensor, topk_ids: Tensor, topk_weights: Tensor) -> Tensor:
        """Collective on the engine group, including ranks with zero tokens."""
        args, _ = self.layers[layer]
        n = x.size(0)
        if not 0 <= n <= self.layout["limit"]:
            raise ValueError(f"forward: tokens={n}, limit={self.layout['limit']}")
        tensors = (x, topk_ids, topk_weights)
        for p, t, dtype in zip(
            self.inputs, tensors, (torch.bfloat16, torch.int32, torch.float32), strict=True
        ):
            if (
                t.device != self.device
                or t.dtype != dtype
                or t.shape != (n, p["columns"])
                or not t.is_contiguous()
            ):
                raise ValueError(
                    f"forward: {p['key']} requires contiguous {dtype} "
                    f"[{n},{p['columns']}] on {self.device}"
                )
            struct.pack_into("Q", args, p["offset"], t.data_ptr())
        with torch.cuda.device(self.device):
            if torch.cuda.current_stream() != self.stream:
                raise RuntimeError("forward: use the engine's creation stream")
            y = x.new_empty((n, self.output["columns"]))
            struct.pack_into("Q", args, self.output["offset"], y.data_ptr())
            self.round += 1
            for p in self.params:
                kind = p["source"]
                if kind in ("tokens", "round"):
                    struct.pack_into("I", args, p["offset"], self.round if kind == "round" else n)
                elif kind == "tma" and p["parent"] >= 0 and n:
                    source = self.params[p["parent"]]
                    if source["source"] == "input":
                        self._map(args, p, tensors[source["index"]].data_ptr(), n)
            self.local[: self.layout["clear"]].zero_()
            self.kernel.launch(self.stream.cuda_stream, args)
            return y
