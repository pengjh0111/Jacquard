"""Bound the cost of having idle MMA groups poll the independent queues."""

import json
import subprocess
import tempfile
from pathlib import Path
from statistics import median

import yaml
from jqbench import env

env.require_idle(0)
stamp = env.stamp()
if stamp["dirty"]:
    raise SystemExit("expected a clean tree")
target = yaml.safe_load(Path("targets/sm90a.yaml").read_text())
with tempfile.TemporaryDirectory() as folder:
    binary = Path(folder) / "selector"
    cmd = [
        "nvcc",
        "-std=c++20",
        "--expt-relaxed-constexpr",
        "-O3",
        "-Ilib",
        "-Ithird_party/cutlass/include",
        "-arch=" + target["nvcc_arch"],
        str(Path(__file__).with_suffix(".cu")),
        "-o",
        str(binary),
    ]
    subprocess.run(cmd, check=True)
    samples = json.loads(subprocess.check_output([binary]))
# Drop the first iteration of each series to exclude initial page migration.
print(
    json.dumps(
        dict(
            stamp=stamp,
            build=cmd,
            samples=samples,
            cycles={k: median(v[1:]) for k, v in samples.items()},
        )
    )
)
