"""Force four dependent instructions per unrolled iteration and verify the device text."""

import os
import subprocess
import sys
from pathlib import Path

p = Path(__file__).resolve().parents[4]
d = Path(os.environ["JQ_DIAG"])
source = (p / "bench/probe/p18_frontend.cu").read_text()
line = next(x for x in source.splitlines() if "mad.lo.u32" in x)
source = source.replace("i < N;", "i < N / 4;").replace(line, "{\n" + (line + "\n") * 4 + "}")
(d / "straight.cu").write_text(source)
subprocess.run(
    [
        "nvcc",
        "-gencode",
        "arch=compute_90a,code=sm_90a",
        "-std=c++20",
        "-lineinfo",
        "--expt-relaxed-constexpr",
        "-O3",
        "-I" + str(p / "lib"),
        "-I" + str(p / "bench/probe"),
        "-I" + str(p / "third_party/cutlass/include"),
        d / "straight.cu",
        "-lcuda",
        "-o",
        d / "straight",
    ],
    check=True,
)
details = subprocess.check_output(["cuobjdump", "-elf", d / "straight"], text=True)
sizes = sorted(
    int(x.split()[2], 16)
    for x in details.splitlines()
    if "linearILi" in x and x.strip().startswith("0x")
)
print(sizes)
assert all(0 <= a - b * 1024 < 1024 for a, b in zip(sizes, [4, 16, 64, 256], strict=True))
(d / "linear.txt").write_text(
    "cuobjdump -elf, linear function lengths in bytes\n" + str(sizes) + "\n"
)
subprocess.run(
    [sys.executable, Path(__file__).resolve().parents[1] / "probe.py", "straight", "icache"],
    check=True,
)
