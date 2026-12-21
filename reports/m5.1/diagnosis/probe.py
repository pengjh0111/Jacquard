"""Admit a single device before running one probe family."""

import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from jqbench import env

root = Path(os.environ["JQ_DIAG"])
env.require_idle(0)
stamp = env.stamp()
stamp["uuid"] = str(torch.cuda.get_device_properties(0).uuid)
assert not stamp["dirty"]
command = sys.argv[1:]
name = command[-1]
with (root / "data" / (name + ".jsonl")).open("w") as f:
    print(json.dumps(stamp), file=f, flush=True)
    subprocess.run([root / command[0], *command[1:]], stdout=f, check=True)
