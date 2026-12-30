import os
import shlex
import sys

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
        ("%jq_ops", config.jq_ops),
        ("%inputs", os.path.join(config.test_source_root, "Inputs")),
    )
)

for key in ("JQ_QWEN3_30B_A3B_PATH", "JQ_GLM_4_5_AIR_PATH"):
    if key in os.environ:
        config.environment[key] = os.environ[key]
config.environment["CUDA_VISIBLE_DEVICES"] = ""
config.environment["PYTHONPATH"] = os.path.abspath(
    os.path.join(config.test_source_root, "../../python")
)
config.substitutions.insert(0, ("%layer", "%python %inputs/layer.py"))
config.substitutions.append(
    (
        "%tile",
        "--jq-graph-to-tile --jq-tile-decompose=ops="
        + shlex.quote(config.jq_ops)
        + " --jq-tile-events",
    )
)
