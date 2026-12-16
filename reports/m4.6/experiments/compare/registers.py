"""Reproduce the shared prologue register audit on W5."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import jacquard as jq
from compare.workloads import SPECS
from jqbench.env import require_idle, stamp

require_idle(0)
result = {"stamp": stamp(), "allocations": []}
if result["stamp"]["dirty"]:
    raise SystemExit("clean checkout required")
spec = replace(jq.MoESpec.from_json(SPECS["W5"]), buckets=(256, 512, 1024))
for producer in (128, 120):
    override = {"warps.shared_router_producer_regs": producer}
    artifact = jq.compile(spec, policy_overrides=override)
    for kernel in artifact.manifest["kernels"]:
        b = kernel["bucket"]
        key = artifact.schedule["buckets"][str(b)]["compile"]["kernel"]
        result["allocations"].append(
            dict(
                bucket=b,
                registers=key["registers"],
                widths=key["widths"],
                states=key["states"],
                resources=kernel["resources"],
            )
        )
Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n")
