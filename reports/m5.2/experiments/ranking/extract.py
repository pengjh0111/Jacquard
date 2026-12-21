"""Recover compiler estimates for the predeclared menu from its original build products."""

import gzip
import json
import os
import re
import subprocess
from pathlib import Path

root = Path(os.environ["JQ_DIAG"])
with gzip.open(root / "grid.jsonl.gz", "rt") as f:
    trials = list(map(json.loads, f))
choices = {(x["w"], x["mode"], x["name"]) for x in trials if "error" not in x and not x["minimum"]}
choices.update((w, m, "L0") for w, m, _ in list(choices))
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
assert all(x["stamp"]["commit"] == commit and not x["stamp"]["dirty"] for x in trials)
with gzip.open(root / "ranking.jsonl.gz", "wt") as out:
    for w, m, choice in sorted(choices):
        folder = root / "art" / w / m / choice / "prod"
        c = json.loads((folder / "compile_report.json").read_text())
        k = json.loads((folder / "manifest.json").read_text())["kernels"][0]
        report = (folder / "ptxas.log").read_text()
        header = dict(trials[0]["stamp"], command="bash reports/m5.2/experiments/ranking/run.sh")
        print(
            json.dumps(
                dict(
                    stamp=header,
                    w=w,
                    mode=m,
                    choice=choice,
                    trials=len(c["layout_search"]),
                    probes=len(c["legal_menu"]),
                    resources=k["resources"],
                    ptxas_ms=float(re.search(r"Compile time = ([0-9.]+) ms", report)[1]),
                    cubin_bytes=(folder / "kernel.cubin").stat().st_size,
                    estimates=c["predictions"],
                ),
                separators=(",", ":"),
            ),
            file=out,
        )
