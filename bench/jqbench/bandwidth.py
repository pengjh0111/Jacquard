from functools import cache
from statistics import median

import torch


@cache
def measure(device: int) -> float:
    size = 2 * 1024**3
    with torch.cuda.device(device):
        src = torch.empty(size, dtype=torch.uint8, device="cuda").random_()
        dst = torch.empty_like(src)
        for _ in range(3):
            dst.copy_(src)
        pairs = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(20)
        ]
        for begin, end in pairs:
            begin.record()
            dst.copy_(src)
            end.record()
        pairs[-1][1].synchronize()
        return 2 * size * 1e3 / median(begin.elapsed_time(end) for begin, end in pairs)
