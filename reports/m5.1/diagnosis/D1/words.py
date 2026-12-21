"""Measure the 64-bit lease word and the production ordering of notify."""

import os
import subprocess
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[4]
root = Path(os.environ["JQ_DIAG"])
s = (repo / "bench/probe/p18_frontend.cu").read_text()
s = s.replace(
    "cuda::atomic_ref<unsigned, cuda::thread_scope_device> ref(*target);",
    "cuda::atomic_ref<uint64_t, cuda::thread_scope_device> ref("
    "*reinterpret_cast<uint64_t *>(target+4)); uint64_t value=0;",
)
s = (
    s.replace("state(3)", "state(8)")
    .replace(
        "x = ld_acquire_gpu(target + (x & 2));",
        "value = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>("
        "*reinterpret_cast<uint64_t *>(target+4+(value & 2))).load("
        "cuda::memory_order_acquire);",
    )
    .replace("ref.compare_exchange_strong(x, x,", "ref.compare_exchange_strong(value, value,")
)
s = s.replace(
    "red_add_relaxed_gpu(target, 1);\n        fence_acq_rel_gpu();",
    "fence_acq_rel_gpu();\n        red_add_relaxed_gpu(target, 1);",
)
s = s.replace(
    "samples[0] = globaltimer_ns() - start;",
    "samples[0] = globaltimer_ns() - start; target[3]=value;",
)
s = s.replace('string(argv[1]) == "operations"', 'string(argv[1]) == "lease64"')
cu = root / "lease64.cu"
cu.write_text(s)
subprocess.run(
    [
        "nvcc",
        "-arch=sm_90a",
        "-std=c++20",
        "-lineinfo",
        "--expt-relaxed-constexpr",
        "-O3",
        "-I" + str(repo / "lib"),
        "-I" + str(repo / "bench/probe"),
        "-I" + str(repo / "third_party/cutlass/include"),
        cu,
        "-lcuda",
        "-o",
        root / "lease64",
    ],
    check=True,
)
subprocess.run(
    [sys.executable, Path(__file__).resolve().parents[1] / "probe.py", "lease64", "lease64"],
    check=True,
)
