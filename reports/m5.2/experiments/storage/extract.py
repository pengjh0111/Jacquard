"""Compile device sizeof expressions from the selected generated sources."""

import gzip
import json
import os
import re
import subprocess
from pathlib import Path

root = Path(os.environ["JQ_DIAG"])
fields = {
    "total": "sizeof(Storage)",
    "allocated": "C::smem",
    "phases": "sizeof(Storage::phases)",
    "opening": "sizeof(Storage::opening)",
    "context": "sizeof(Storage::context)",
    "data": "sizeof(Storage::data)",
    "union_offset": "offsetof(Storage,experts)",
    "control": "sizeof(Storage::controller)",
    "worker": "sizeof(Storage::experts)",
    "dispatch": "sizeof(Worker::dispatch)",
    "queues": "sizeof(D::queues)",
    "records": "sizeof(D::records)",
    "frames": "sizeof(D::frames)",
    "mode_bytes": "sizeof(D::mode)",
    "pool": "sizeof(D::pool)",
    "mbarriers": "sizeof(P::full)+sizeof(P::empty)",
    "mail": "sizeof(Worker::mail)",
    "winners": "sizeof(Worker::winners)",
    "page_offset": "offsetof(Worker,pages)",
    "pages": "sizeof(Worker::pages)",
    "resident": "sizeof(Worker::resident)",
}
audit = []
source = []
with gzip.open(root / "admit.jsonl.gz", "rt") as f:
    for i, raw in enumerate(map(json.loads, f)):
        stamp = raw["stamp"]
        assert not stamp["dirty"]
        assert (
            stamp["commit"]
            == subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        )
        stamp["command"] = "bash reports/m5.2/experiments/storage/run.sh"
        w = raw["w"]
        mode = raw["mode"]
        path = root / "art" / w / mode / "L0/prod"
        fragment = (path / "kernel.cu").read_text().split("using C=Config;")[0]
        source.append(fragment.replace("namespace jq::generated0", f"namespace jq::layout{i}"))
        source.append("""
using C=Config;
using Worker=decltype(Storage::experts);
using D=decltype(Worker::dispatch);
using P=decltype(D::pool);
""")
        for name, value in fields.items():
            source.append(f'extern "C" __device__ unsigned measured{i}_{name} = {value};')
        source.append("}")
        audit.append(dict(stamp=stamp, w=w, mode=mode, kernel_bytes=raw["kernel"]["smem_bytes"]))
cu = root / "storage.cu"
cu.write_text("\n".join(source))
ptx = root / "storage.ptx"
subprocess.run(
    [
        "nvcc",
        "-std=c++20",
        "--expt-relaxed-constexpr",
        "-arch=compute_90a",
        "-Ilib",
        "-Ithird_party/cutlass/include",
        "--ptx",
        str(cu),
        "-o",
        str(ptx),
    ],
    check=True,
)
code = ptx.read_text()
with gzip.open(root / "storage.jsonl.gz", "wt") as out:
    for i, row in enumerate(audit):
        for key in fields:
            row[key] = int(re.search(rf"measured{i}_{key} = (\d+);", code)[1])
        assert row["total"] <= row["allocated"] == row["kernel_bytes"]
        print(row["w"], row["mode"], row["total"], row["allocated"])
        print(json.dumps(row), file=out)
