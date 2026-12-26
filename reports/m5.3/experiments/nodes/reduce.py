"""List every graph node during ten independent replays of one layer."""

import json
import os
import sqlite3
from pathlib import Path

out = Path(os.environ["OUT"])
doc = json.loads((out / "index.json").read_text())
with sqlite3.connect(out / "nodes.sqlite") as db:
    tables = {s for (s,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for row in doc["rows"]:
        ((start, end),) = db.execute(
            "SELECT start,end FROM NVTX_EVENTS WHERE text=?", (row["tag"],)
        ).fetchall()
        nodes = db.execute(
            """SELECT s.value,k.start-?,k.end-k.start,k.graphNodeId,k.streamId,
                        k.gridX,k.blockX,k.dynamicSharedMemory FROM CUPTI_ACTIVITY_KIND_KERNEL k
                        JOIN StringIds s ON s.id=k.shortName
                        WHERE k.start BETWEEN ? AND ? ORDER BY k.start""",
            (start, start, end),
        ).fetchall()
        assert len(nodes) == 10 and all(n[0] == "jq_moe" and n[3] for n in nodes)
        assert len({n[3:] for n in nodes}) == 1
        row["nodes_ns"] = nodes
        for kind in ("MEMCPY", "MEMSET"):
            table = "CUPTI_ACTIVITY_KIND_" + kind
            if table in tables:
                ((count,),) = db.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE start BETWEEN ? AND ?", (start, end)
                ).fetchall()
                row[kind] = count
                assert not count
        print(row["tag"], len(nodes), nodes[0])
(out / "nodes.json").write_text(json.dumps(doc, indent=2))
