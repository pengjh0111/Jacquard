"""Retain GPU kernel events inside the measured generation regions."""

import json
import os
import sqlite3
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import torch

summary = dict(
    command="bash reports/m5.2/experiments/vllm/run.sh",
    commit=Path("commit").read_text().strip(),
    dirty=False,
    versions={k: version(k) for k in ("torch", "vllm", "transformers", "jacquard")},
    gpu=os.environ["CUDA_VISIBLE_DEVICES"],
    uuid=str(torch.cuda.get_device_properties(0).uuid),
    runs={},
)
for name in ("eager", "worker", "run1", "run0"):
    log = Path(name + ".log").read_text().splitlines()
    rows = [json.loads(x.removeprefix("GENERATED ")) for x in log if x.startswith("GENERATED ")]
    assert [r["batch"] for r in rows] == [1, 3, 2, 1]
    summary["runs"][name] = rows
    if not name.startswith("run"):
        continue
    with sqlite3.connect(name + ".sqlite") as db:
        regions = db.execute(
            "SELECT start,end,text FROM NVTX_EVENTS WHERE text like 'batch-%' ORDER BY start"
        ).fetchall()
        assert len(regions) == len(rows)
        for (start, end, label), row in zip(regions, rows, strict=True):
            assert label == f"batch-{row['batch']}"
            events = db.execute(
                """SELECT s.value,k.start-?,k.end-k.start,k.graphNodeId
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                WHERE k.start BETWEEN ? AND ? ORDER BY k.start""",
                (start, start, end),
            ).fetchall()
            row["kernel_counts"] = Counter(e[0] for e in events)
            row["expert_events_ns"] = [
                e
                for e in events
                if e[0] in ("jq_moe", "topkGatingSoftmax", "fused_moe_kernel", "moe_sum_kernel")
            ]
            assert row["kernel_counts"]["topkGatingSoftmax"] == 12
            assert row["kernel_counts"].get("jq_moe", 0) == (12 if name == "run1" else 0)
            if name == "run1":
                assert not row["kernel_counts"].get("fused_moe_kernel", 0)
            print(name, label, Counter((e[0], bool(e[3])) for e in row["expert_events_ns"]))
Path("vllm.json").write_text(json.dumps(summary, indent=2) + "\n")
