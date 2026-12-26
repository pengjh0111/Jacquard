"""Run full hot layer-zero comparisons. The peer reads the same canonical weight file."""

import json
import os
from pathlib import Path

import torch
from compare.run import Worker, admit, bandwidth, rounds
from run_arms import ROOT, Dataset, arm, cases, env

env.require_idle(0)
stamp = env.stamp()
stamp.update(
    seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid), bandwidth=bandwidth.measure(0)
)
assert not stamp["dirty"]
folder = ROOT / "hot"
folder.mkdir(exist_ok=True)
groups = {}
for w, r, b in cases():
    groups.setdefault((w, "internal" if r == "natural" else "external"), []).append((r, b))
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    for (w, mode), keys in groups.items():
        ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
        jobs = {}
        for r, b in keys:
            job, traffic = ds.job(b, r)
            job.update(layers=1, states=job["states"][:1])
            jobs[r, b] = job
        arm(ds, mode, jobs, stamp, "hot")
        torch.cuda.empty_cache()
peer = "sglang-triton"
worker = Worker("/workspace/llm-stack/envs/sglang/bin/python", "")
try:
    for (w, _mode), keys in groups.items():
        ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
        checks = [admit(worker, peer, ds, b, "uniform") for b in [8, 64]]
        assert all("error" not in c for c in checks)
        for r, b in keys:
            dest = folder / f"{w}-{r}-{b}.json"
            x = json.loads(dest.read_text())
            if "peer" in x:
                continue
            tests = list(checks)
            if r == "natural":
                tests.append(admit(worker, peer, ds, b, r))
                assert "error" not in tests[-1]
            job, traffic = ds.job(b, r)
            job.update(layers=1, states=job["states"][:1])
            series = rounds({peer: worker}, job, {peer: None}, traffic, stamp["bandwidth"])
            assert series[-1]["results"][peer]["graph"]
            x.update(peer=series, checks=tests)
            dest.write_text(json.dumps(x, allow_nan=False))
            print(w, r, b, "peer", series[-1]["results"][peer]["median"])
finally:
    worker.close()
