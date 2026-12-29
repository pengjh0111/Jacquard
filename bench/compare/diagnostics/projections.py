"""Load one set of BF16 projection bodies for isolated L0 through L3 comparisons."""

import ctypes as ct
import math
import re
import subprocess
from collections import Counter
from pathlib import Path

import torch
import yaml
from compare.observations import sha
from jacquard import driver


def instructions(path: Path) -> dict:
    dump = subprocess.check_output(["cuobjdump", "-sass", path], text=True)
    result = {}
    for entry in dump.split("Function : ")[1:]:
        symbol, body = entry.split("\n", 1)
        name = subprocess.check_output(["c++filt", symbol.strip()], text=True)
        match = re.search(r"::project<(\d+)u, (true|false)>", name)
        if not match:
            continue
        key = "1" if match[2] == "true" else match[1]
        if key in result or (match[2] == "true" and match[1] != "8"):
            raise ValueError(f"unexpected projection template {name}")
        ops = Counter(re.findall(r"/\*[0-9a-f]+\*/\s+(?:@!?\w+\s+)?([A-Z][\w.]*)", body))
        result[key] = dict(symbol=name.strip(), sha256=sha(body.encode()), instructions=ops)
    if set(result) != {"1", "8", "16", "32", "128"}:
        raise ValueError(f"missing projection SASS, found {list(result)}")
    return result


def build(out: Path) -> dict:
    source = Path(__file__).with_suffix(".cu")
    props = torch.cuda.get_device_properties(0)
    pkg = driver.package_dir()
    (target,) = [
        cfg
        for path in (pkg / "targets").glob("*.yaml")
        if (cfg := yaml.safe_load(path.read_text()))["compute_capability"]
        == [props.major, props.minor]
    ]
    arch = target["nvcc_arch"]
    command = [
        "nvcc",
        "-std=c++20",
        "-O3",
        f"--generate-code=arch={arch.replace('sm_', 'compute_')},code={arch}",
        "-lineinfo",
        "-Xptxas=-v",
        "-Xcompiler=-fPIC",
        "-shared",
        "--expt-relaxed-constexpr",
        f"-I{pkg / 'include'}",
        str(source),
        "-lcuda",
        "-o",
        str(out / "project.so"),
    ]
    log = subprocess.run(command, capture_output=True, text=True)
    (out / "ptxas.log").write_text(log.stdout + log.stderr)
    if log.returncode or re.search(r"\bC75(?:07|08|09|10|15)\b", log.stderr):
        raise RuntimeError(log.stderr)
    return dict(
        command=command,
        diagnostics=log.stderr,
        source=sha(source.read_bytes()),
        binary=sha((out / "project.so").read_bytes()),
        code=instructions(out / "project.so"),
    )


class Projection:
    def __init__(self, library: Path, data: dict, width: int):
        lib = ct.CDLL(str(library))
        ptr, uint = ct.c_void_p, ct.c_uint
        lib.encode_host.argtypes = [ptr, ptr, uint, uint, uint, uint]
        lib.launch.argtypes = [ptr] * 6 + [uint] * 6 + [ptr]
        self.data = data
        self.lib = lib
        self.width = width
        self.tokens = 64 if width == 128 else width
        self.outputs = 128 if width == 128 else 64
        self.m, self.h = data["x"].shape
        self.i = data["hidden"].shape[1]
        self.blocks = math.ceil(self.m / self.tokens)
        self.maps = torch.empty((6, 128), device=data["x"].device, dtype=torch.uint8)
        host = torch.empty_like(self.maps, device="cpu")
        self.counters = torch.zeros((self.blocks, 2), device=self.maps.device, dtype=torch.int32)

        def encode(tensor, idx, height):
            status = lib.encode_host(tensor.data_ptr(), host.data_ptr(), idx, *tensor.shape, height)
            if status:
                raise RuntimeError(f"TMA slot {idx}: {status}")

        for idx, matrix in enumerate(("w13", "w2")):
            encode(data[matrix], idx, 64)
        for idx, matrix in enumerate(("x", "hidden")):
            encode(data[matrix], 2 + idx * 2, self.tokens)
            encode(data[matrix], 3 + idx * 2, self.m % self.tokens or self.tokens)
        # The allocator can reuse a buffer still being read on this stream.
        # Upload the whole table in stream order, before any graph capture.
        self.maps.copy_(host)
        self.pointers = [
            v.data_ptr()
            for v in (self.maps, data["hidden"], data["slots"], data["scores"], self.counters)
        ]
        info = (ct.c_int * 5)()
        self.run(0, 0, info)
        self.resources = dict(
            zip(("active", "regs", "static", "dynamic", "local"), info, strict=True)
        )
        self.sms = torch.cuda.get_device_properties(0).multi_processor_count

    def run(self, op: int, grid: int, info=None) -> None:
        code = self.lib.launch(
            *self.pointers,
            torch.cuda.current_stream().cuda_stream,
            self.m,
            self.h,
            self.i,
            op,
            self.width,
            grid,
            info,
        )
        if code:
            raise RuntimeError(f"projection width={self.width}, grid={grid}, op={op}: {code}")

    def tasks(self, up: bool) -> int:
        return self.blocks * ((2 * self.i if up else self.h) // self.outputs)

    def menu(self):
        for up in (True, False):
            phase = "up" if up else "down"
            op = int(not up)
            tasks = self.tasks(up)
            yield "L0", phase, op, tasks
            yield "L1", phase, op, min(self.sms, tasks)
            # Hold the task set and grid fixed. Give a CTA multiple units.
            grid = min(self.sms, max(1, tasks // 4))
            yield "L2-single", phase, op, grid
            yield "L2-prime", phase, op + 3, grid
        yield "L3", "both", 2, min(self.sms, max(self.tasks(True), self.tasks(False)))
