"""Replay internal layer zero selections at the external operator boundary."""

import os
from pathlib import Path

import torch
from run_arms import ROOT, Dataset, admit, arm, bindings, cases, env, setup, tensor

env.require_idle(0)
stamp = env.stamp()
assert not stamp["dirty"]
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    for w in dict.fromkeys(k for k, r, b in cases() if r == "natural"):
        ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
        engine = setup(ds, "internal", "F1", "prod", 1)
        jobs = {}
        for k, r, b in cases():
            if k != w or r != "natural":
                continue
            job = ds.job(b, r)[0]
            data = tensor(job["data"])
            raw = bindings(engine, data, 1)[0][0]()
            admit(engine, data, raw, ds, tensor(ds.state(0)))
            _, ids, weights = raw
            path = ROOT / f"{w}-{b}.pt"
            torch.save(dict(x=data["x"].cpu(), ids=ids.cpu(), weights=weights.cpu()), path)
            jobs["frozen", b] = dict(data=str(path), layers=1)
        del engine
        arm(ds, "external", jobs, stamp)
        torch.cuda.empty_cache()
