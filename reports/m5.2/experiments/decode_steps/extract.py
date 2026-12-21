"""Extract CUDA graph replay boundaries from Nsight Systems' API correlation IDs."""

import gzip
import json
import os
import sqlite3
from collections import defaultdict
from pathlib import Path

root = Path(os.environ["OUT"])
data = json.loads((root / "vllm.json").read_text())
stamp = {k: data[k] for k in ("commit", "dirty", "uuid", "versions")}
stamp["command"] = "bash reports/m5.2/experiments/decode_steps/run.sh"
runs = data["runs"]
with gzip.open(root / "steps.jsonl.gz", "wt") as out:
    for arm in (0, 1):
        with sqlite3.connect(f"file:{root}/run{arm}.sqlite?mode=ro", uri=True) as db:
            regions = db.execute(
                "SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'batch-%' ORDER BY start"
            ).fetchall()
            assert len(regions) == 4
            for i, (start, end, name) in enumerate(regions):
                groups = defaultdict(list)
                for cid, k, ts, te, node in db.execute(
                    """SELECT e.correlationId,s.value,e.start,e.end,e.graphNodeId
                    FROM CUPTI_ACTIVITY_KIND_KERNEL e JOIN StringIds s ON e.shortName=s.id
                    WHERE e.start BETWEEN ? AND ? AND e.graphNodeId>0 ORDER BY e.start""",
                    (start, end),
                ):
                    groups[cid].append([k, ts - start, te - start, node])
                # Prefill may have piecewise captures. Each subsequent single-token
                # decode uses one complete backbone graph with both layer routes.
                decode = [
                    (cid, events)
                    for cid, events in groups.items()
                    if sum(e[0] == "topkGatingSoftmax" for e in events) == 2
                ]
                assert len(decode) == 5
                a, b = (runs["run" + str(j)][i] for j in (0, 1))
                assert name == "batch-" + str(a["batch"]) and a["batch"] == b["batch"]
                for step, (cid, events) in enumerate(decode, 1):
                    same = all(
                        u[:step] == v[:step] for u, v in zip(a["tokens"], b["tokens"], strict=True)
                    )
                    assert sum(e[0] == "jq_moe" for e in events) == 2 * arm
                    assert sum(e[0] == "fused_moe_kernel" for e in events) == 4 * (1 - arm)
                    print(
                        json.dumps(
                            dict(
                                stamp=stamp,
                                arm=arm,
                                request_batch=i,
                                b=a["batch"],
                                position=step,
                                same_prefix=same,
                                correlation=cid,
                                events=events,
                            )
                        ),
                        file=out,
                    )
