"""Admit the tuned SGLang Triton backend alongside native R."""

import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from baseline import cases
from collect import ROOT
from compare.run import Dataset, Worker, admit, bandwidth, env, rounds

env.require_idle(0)
stamp = env.stamp()
assert not stamp["dirty"]
stamp.update(
    seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid), bandwidth=bandwidth.measure(0)
)
peer = "/workspace/llm-stack/envs/sglang/bin/python"

stamp["version"] = subprocess.check_output(
    [peer, "-I", "-c", "from importlib.metadata import version;print(version('sglang'))"], text=True
).strip()
assert stamp["version"] == "0.5.5"
workers = {"sglang-triton": Worker(peer, ""), "jq-default": Worker(sys.executable, "")}
folder = ROOT / "peer"
folder.mkdir(exist_ok=True)
try:
    for w in ["W1", "W4", "W5", "W2", "W3"]:
        ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
        checks = {k: [admit(v, k, ds, b, "uniform") for b in (8, 64)] for k, v in workers.items()}
        assert all("error" not in check for rows in checks.values() for check in rows), checks
        for key, r, b in cases():
            if key != w:
                continue
            f = folder / f"{w}-{r}-{b}.json"
            if f.exists():
                continue
            validations = (
                {k: admit(v, k, ds, b, r) for k, v in workers.items()} if r == "natural" else {}
            )
            assert all("error" not in c for c in validations.values()), validations
            job, traffic = ds.job(b, r)
            attempts = rounds(workers, job, dict.fromkeys(workers), traffic, stamp["bandwidth"])
            entry = dict(
                w=w,
                r=r,
                b=b,
                stamp=stamp,
                checks=checks,
                validations=validations,
                attempts=attempts,
                layers=job["layers"],
            )
            f.write_text(json.dumps(entry, allow_nan=False))
            print(
                w,
                r,
                b,
                [x.get("median", x.get("error")) for x in attempts[-1]["results"].values()],
                flush=True,
            )
finally:
    for v in workers.values():
        v.close()
