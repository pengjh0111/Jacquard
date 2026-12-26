"""Recheck broad high-token regressions on the release seed, with disjoint data cache."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "regression"))
from compare_policy import env, run  # noqa: E402

env.require_idle(0)
stamp = env.stamp()
assert not stamp["dirty"]
stamp.update(uuid=str(torch.cuda.get_device_properties(0).uuid))
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    for w in ("W2", "W1", "W3", "W4", "W5"):
        for m in ("external", "internal"):
            run(w, m, 7301, stamp, tail=True)
