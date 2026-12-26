"""Compare the two deterministic caches by tensor content, including the ABBA layers."""

import csv
import hashlib
import json
import os
from pathlib import Path

import torch
from jqbench import env

rows = list(csv.DictReader((Path(os.environ["E"]).parent / "results/release.csv").open()))
base = Path(os.environ["JQ_CACHE"])
other = Path(os.environ["TAIL_CACHE"])
stamp = env.git_state()
stamp.update(command="bash reports/m5.3/experiments/review/run.sh inputs", seed=7301)
assert not stamp["dirty"] and stamp["commit"].startswith("20b3dfd")


def hashes(path):
    d = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    return {
        k: dict(
            shape=list(t.shape),
            dtype=str(t.dtype),
            sha256=hashlib.sha256(t.contiguous().view(torch.uint8).numpy()).hexdigest(),
        )
        for k, t in d.items()
    }


required = set()
tail = set()
for row in rows:
    w, b, r = row["w"], int(row["b"]), row["route"]
    for name in [f"{b}_{r}.pt", *(f"layer{i}.pt" for i in range(int(row["layers"])))]:
        rel = f"{w}/7301/{name}"
        required.add(rel)
        if b >= 256:
            tail.add(rel)
records = {k: hashes(base / k) for k in sorted(required)}
assert all(records[k] == hashes(other / k) for k in sorted(tail))
print(json.dumps(dict(stamp=stamp, hashes=records, verified_tail=sorted(tail))))
