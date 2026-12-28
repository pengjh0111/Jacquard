"""Capture one ordered record stream per physical warp on a single launch."""

import re
from pathlib import Path

import numpy as np
import torch
from jacquard import driver

DTYPE = np.dtype([("time", "<u8"), ("code", "<u4"), ("value", "<u4")])


class Recorder:
    def __init__(self, kernel: dict):
        self.grid = kernel["grid"]
        self.warps = kernel["threads"] // 32
        text = (driver.package_dir() / "include/jq/common/timing.cuh").read_text()
        (capacity,) = re.findall(r"constexpr unsigned capacity = (\d+);", text)
        self.capacity = int(capacity)
        prefix = 9 * self.grid
        self.storage = torch.empty(
            prefix + 2 * (self.capacity + 1) * self.grid * self.warps,
            device="cuda",
            dtype=torch.int64,
        )
        self.stamps = self.storage[:prefix].view(self.grid, 9)
        self.records = self.storage[prefix:].view(self.grid * self.warps, self.capacity + 1, 2)

    def save(self, file: Path) -> tuple:
        counts = (
            self.records[:, 0, 1].view(-1, 1).contiguous().view(torch.int32)[:, 0].cpu().numpy()
        )
        if (counts < 0).any() or (counts > self.capacity).any():
            raise ValueError(f"timeline overflow {counts.max()} / {self.capacity}")
        stamps = self.stamps.cpu().numpy()
        if np.any(stamps[:, 0] <= 0) or np.any(stamps[:, 8] < stamps[:, 0]):
            raise ValueError("incomplete CTA stamps")
        top = int(counts.max())
        valid = np.arange(top)[None, :] < counts[:, None]
        records = (
            self.records[:, 1 : top + 1]
            .contiguous()
            .cpu()
            .numpy()
            .view(DTYPE)
            .reshape(len(counts), top)[valid]
        )
        with file.open("xb") as out:
            np.savez_compressed(out, counts=counts, stamps=stamps, records=records)
        return counts, stamps, records
