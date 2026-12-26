"""Force matching or extreme split rules and row orientation at fixed dispatch."""

import json
import os
from pathlib import Path

import torch
from collect import ROOT
from jacquard import CompileError
from trials import Dataset, compare, env

import build

env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    for arm in ["F1", "F2"]:
        for w in ["W1", "W5", "W4"]:
            ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
            m = "internal"
            jobs = {("natural", b): ds.job(b, "natural")[0] for b in [1, 16, 32, 64, 1024]}
            s = build.load(build.path(w, m, arm)).schedule
            end = s["limits"]["max_tokens"]
            for label, changes in [
                ("split", {"tables.sigma": 0, "tables.lease_target": [dict(end=end, cost=1)]}),
                ("nosplit", {"tables.sigma": 65536}),
                *[
                    (
                        f"row{n}",
                        {
                            "tables.strategy": [
                                dict(
                                    end=end,
                                    width=n,
                                    S=1,
                                    kind="packed",
                                    resident_width=8,
                                    outer_width=8,
                                )
                            ]
                        },
                    )
                    for n in (8, 16, 32)
                ],
            ]:
                try:
                    compare(ds, m, arm, arm, label, changes, jobs, stamp)
                except CompileError as exc:
                    if "32-bit phase price overflow" not in str(exc):
                        raise
                    reject = ROOT / "rejected"
                    reject.mkdir(exist_ok=True)
                    (reject / f"{w}-{arm}-{label}.json").write_text(
                        json.dumps(
                            dict(
                                stamp=stamp,
                                w=w,
                                arm=arm,
                                label=label,
                                error=str(exc),
                                changes=changes,
                            )
                        )
                    )
                    print("rejected", w, arm, label, flush=True)
                torch.cuda.empty_cache()
