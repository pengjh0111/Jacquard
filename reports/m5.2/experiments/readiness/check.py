"""Replay unordered hidden completions through HiddenReady and LocalSet."""

import ctypes
import gzip
import json
import os
from pathlib import Path
from random import Random

import torch
from jqbench import env

root = Path(os.environ["OUT"])
env.require_idle(0)
stamp = env.stamp()
stamp.update(uuid=str(torch.cuda.get_device_properties(0).uuid), seed=5721)
assert not stamp["dirty"]
rng = Random(stamp["seed"])
cases = []
orders = []
ranges = []
steps = 32 * 16
for _ in range(1024):
    blocks = rng.randint(1, 32)
    target = rng.randint(1, 16)
    cases.append([blocks, rng.choice([8, 16, 32, 64, 128]), target, rng.choice([1, 2, 4, 8, 16])])
    order = list(range(blocks)) * target
    rng.shuffle(order)
    orders.append(order + [0] * (steps - len(order)))
    spans = []
    for _ in range(16):
        a = rng.randrange(blocks * 4)
        spans.append([a, a + rng.randint(1, 2 * blocks + 1)])
    ranges.append(spans)
n = len(cases)
args = [
    torch.zeros((n, 32 * 128 + 3), device="cuda", dtype=torch.int32),
    *[torch.tensor(v, device="cuda", dtype=torch.int32) for v in (cases, orders, ranges)],
    torch.empty((n, steps + 1), device="cuda", dtype=torch.int32),
]
torch.cuda.synchronize()
run = ctypes.CDLL(str(root / "ready.so")).run
run.argtypes = [ctypes.c_uint, ctypes.c_uint] + 5 * [ctypes.c_void_p]
status = run(n, steps, *[a.data_ptr() for a in args])
assert status == 0, status
observed = args[-1].tolist()
with gzip.open(root / "readiness.jsonl.gz", "wt") as f:
    for case, order, span, raw in zip(cases, orders, ranges, observed, strict=True):
        end = case[0] * case[2]
        print(
            json.dumps(
                dict(stamp=stamp, case=case, order=order[:end], ranges=span, values=raw[: end + 1])
            ),
            file=f,
        )
