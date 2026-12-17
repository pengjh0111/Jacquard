"""Verify that every tuned shape covers all comparison sizes and uses the override grid."""

import json
import sys
from pathlib import Path

from compare.tune import candidates
from compare.workloads import SPECS

configs, stamps = map(Path, sys.argv[1:])
grid = list(candidates())
for framework in ("vllm", "sglang"):
    stamp = json.loads((stamps / f"{framework}_stamp.json").read_text())
    assert not stamp["dirty"]
    device = stamp["gpu"]["name"].replace(" ", "_")
    for name, path in SPECS.items():
        spec = json.loads(path.read_text())
        filename = f"E={spec['num_experts']},N={spec['intermediate']},device_name={device}.json"
        rows = json.loads((configs / framework / filename).read_text())
        assert set(map(int, rows)) == set(spec["buckets"]) | {3, 24, 200, 700}, filename
        assert all(row in grid for row in rows.values()), filename
        print(framework, name, len(rows), len(grid), stamp["commit"])
