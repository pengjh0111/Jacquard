"""Correlate the repeated, ordered kernel launches within the measured NVTX ranges."""

import json
import sqlite3
import sys
from pathlib import Path
from statistics import median

path = Path(sys.argv[1])
doc = json.loads((path / "index.json").read_text())
with sqlite3.connect(path / "regions.sqlite") as db:
    for row in doc["rows"]:
        tag = "peer-{w}-{r}-{b}".format(**row)
        ((begin, end),) = db.execute(
            "SELECT start,end FROM NVTX_EVENTS WHERE text=?", (tag,)
        ).fetchall()
        nodes = db.execute(
            """SELECT s.value,k.start-?,k.end-k.start,k.graphNodeId
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
        WHERE k.start BETWEEN ? AND ? ORDER BY k.start""",
            (begin, begin, end),
        ).fetchall()
        width, remainder = divmod(len(nodes), 10)
        assert width and not remainder
        row["nodes_ns"] = nodes
        row["medians_ns"] = []
        for i in range(width):
            batch = nodes[i::width]
            assert len({(x[0], x[3]) for x in batch}) == 1 and batch[0][3]
            row["medians_ns"].append((batch[0][0], median(x[2] for x in batch)))
        print(tag, row["medians_ns"])
(path / "regions.json").write_text(json.dumps(doc, indent=2))
