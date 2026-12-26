"""Check the public update path without running a modified layer."""

import json
import os
from pathlib import Path

import jacquard as jq
import torch
from jqbench import env

env.require_idle(0)
stamp = env.stamp()
stamp["uuid"] = str(torch.cuda.get_device_properties(0).uuid)
assert stamp["commit"].startswith("20b3dfd") and not stamp["dirty"]
for w, mode in [("W1", "external"), ("W2", "internal")]:
    src = Path(os.environ["JQ_DIAG"]) / "art" / w / mode / "L0/prod"
    engine = jq.Engine(jq.Artifact(src, json.loads((src / "manifest.json").read_text())))
    before = engine.runtime_schedule()
    old = engine._table.cpu()
    if w == "W1":
        update = {"pool": {"preissue": {"depth": 2}}}
    else:
        update = {"tables": {"feed": ["self"] * len(before["tables"]["feed"])}}
    engine.set_runtime_schedule(update)
    after = engine.runtime_schedule()
    current = engine._table.cpu()
    changed = (old != current).nonzero().flatten().tolist()
    deltas = [k for k in before["tables"] if before["tables"][k] != after["tables"][k]]
    assert changed and deltas == ([] if w == "W1" else ["feed"])
    print(
        json.dumps(
            dict(
                stamp=stamp,
                w=w,
                mode=mode,
                update=update,
                changed_indices=changed,
                table_deltas=deltas,
                preissue=[r["pool"]["preissue"] for r in (before, after)],
                packed=[r["tables"]["up_source_cost"][-2] for r in (before, after)],
            )
        )
    )
    del engine
