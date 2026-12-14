import json
import os
import shlex
import sys
from pathlib import Path

import lit.formats

config = globals()["config"]

config.name = "Jacquard"
config.test_format = lit.formats.ShTest(execute_external=True)
config.suffixes = [".mlir"]
config.excludes = ["Inputs"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = config.jq_test_exec

config.environment["PATH"] = os.pathsep.join(
    [
        os.path.join(config.jq_bin, "jq-opt"),
        os.path.join(config.jq_bin, "jq-compile"),
        config.llvm_bin,
        config.environment.get("PATH", ""),
    ]
)
config.substitutions.extend(
    (name, shlex.quote(value))
    for name, value in (
        ("%python", sys.executable),
        ("%jq_targets", config.jq_targets),
        ("%jq_policy", config.jq_policy),
        ("%jq_ops", config.jq_ops),
        ("%inputs", os.path.join(config.test_source_root, "Inputs")),
    )
)

inputs = Path(config.test_source_root) / "Inputs"
for suffix in ("cc90_4sm", "cc120_test"):
    synthetic = json.loads((inputs / "calibration_synthetic.json").read_text())
    device = json.loads((inputs / f"device_{suffix}.json").read_text())
    cc = "".join(map(str, device["compute_capability"]))
    device["key"] = f"synthetic-cc{cc}-sm{device['num_sms']}-mem{device['mem_clock_khz'] // 1000}"
    synthetic["device"] = device
    path = Path(config.test_exec_root) / f"calibration_{suffix}.json"
    path.write_text(json.dumps(synthetic))
    config.substitutions.append((f"%cost_{suffix}", shlex.quote(str(path))))
