"""Measure variation across counter locations with the same one-CTA claim."""

import argparse
import json
from pathlib import Path

import torch
from calibrate.jqcalibrate import Session
from jqbench import env

parser = argparse.ArgumentParser()
parser.add_argument("--device", type=int, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
torch.cuda.set_device(args.device)
env.require_idle(args.device)
session = Session(args.device)
result = {"stamp": env.stamp(), "rows": session.rows}
session.run(
    "p6_signal",
    [dict(q=3, layout=0, acquire=0, claim=1, m=1, line_offset=i) for i in range(0, 4096, 127)],
)
result["command"] = session.probes["p6_signal"]["command"]
args.out.write_text(json.dumps(result, indent=2) + "\n")
