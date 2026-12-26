"""Hot single-expert projections at equal activation, weights and output extents."""

import ctypes as ct
import json
import math
import os
from pathlib import Path

import torch
from compare.workloads import SPECS
from jqbench import env
from jqbench.timing import time_calls

folder = Path(os.environ["JQ_DIAG"])
lib = ct.CDLL(str(folder / "project.so"))
ptr = ct.c_void_p
lib.descriptor.argtypes = [ptr, ptr, ct.c_uint, ct.c_uint]
lib.project.argtypes = [ptr] * 6 + [ct.c_uint] * 5


def measure(stamp, model, up):
    shape = json.loads(SPECS[model].read_text())
    k, n = shape["hidden"], shape["intermediate"]
    if not up:
        k, n = n, k
    weights = torch.randn((1 + up) * n, k, device="cuda").mul_(1 / k**0.5).bfloat16()
    descriptor = torch.empty(128, dtype=torch.uint8, device="cuda")
    assert lib.descriptor(weights.data_ptr(), descriptor.data_ptr(), len(weights), k) == 0
    for m in [1, 2, 4, 8, 16, 38, 63, 64, 65]:
        x = torch.randn((m, k), device="cuda").bfloat16()
        y = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        score = torch.rand((m,), device="cuda", dtype=torch.float32)
        acc = x.float() @ weights.float().T
        if up:
            g, u = acc.view(m, -1, 2, 8).unbind(2)
            ref = (torch.nn.functional.silu(g) * u).reshape(m, n)
        else:
            ref = score[:, None] * acc
        for tile in (8, 16, 32, 128, 0):
            args = [t.data_ptr() for t in (x, weights, y, score, descriptor)] + [
                torch.cuda.current_stream().cuda_stream,
                m,
                n,
                k,
                up,
                tile,
            ]

            def run(args=args):
                assert lib.project(*args) == 0

            y.fill_(float("nan"))
            run()
            torch.testing.assert_close(y.float(), ref, atol=0.0005, rtol=0.005)
            maximum = float((ref - y.float()).abs().max())
            trial = time_calls([run] * 2)
            blocks = math.ceil(m / (64 if tile == 128 else tile or 1))
            width = 128 if tile == 128 else 64
            wgmma = blocks * len(weights) // width * k // 16 if tile else 0
            yield dict(
                model=model,
                up=up,
                m=m,
                k=k,
                n=n,
                tile=tile,
                max_abs=maximum,
                weight_requested=blocks * weights.numel() * 2,
                wgmma=wgmma,
                stamp=stamp,
                **trial,
            )


env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=1287, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
torch.manual_seed(stamp["seed"])
torch.backends.cuda.matmul.allow_tf32 = False
with (
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
    open(folder / "few.jsonl", "w") as out,
):
    for w in ("W1", "W4"):
        for up in (True, False):
            for row in measure(stamp, w, up):
                print(json.dumps(row), file=out, flush=True)
