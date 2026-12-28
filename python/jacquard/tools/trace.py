"""Decode per-executor work intervals and export Chrome timeline events."""

import json
from pathlib import Path
from typing import Any

import numpy as np

NAMES = (
    "",
    "",
    "",
    "",
    "feed",
    "chain",
    "combine",
    "control",
    "entry",
    "x_ready",
    "logits_done",
    "counts_visible",
    "bootstrap_done",
    "exit",
    "mode_change",
    "migration",
    "grant",
    "select_end",
    "combine_claim",
    "combine_rejoin",
)
RECORD = np.dtype(
    [(name, "<u8") for name in ("t_begin", "t_end")]
    + [
        (name, "<u4")
        for name in (
            "lease",
            "cycles",
            "dispatch_cycles",
            "page_wait",
            "first_wait",
            "event",
            "idle",
        )
    ]
    + [(name, "<u2") for name in ("sm", "warp", "kind")]
    + [("variant", "u1"), ("phase", "u1")]
    + [
        (name, "<u2")
        for name in (
            "expert",
            "block",
            "row",
            "page",
            "pages",
            "executors",
        )
    ]
)


def decode_records(raw: np.ndarray, manifest: dict[str, Any]) -> np.ndarray:
    capacity = manifest["records_per_warp"]
    shards = raw.reshape(-1, capacity + 1, RECORD.itemsize)
    records = []
    for shard in shards:
        count = int(shard[0, :4].view("<u4")[0])
        if count > capacity:
            raise ValueError("trace overflow, increase compile.trace_records")
        if count:
            records.append(shard[1 : count + 1].view(RECORD).ravel())
    data = np.concatenate(records) if records else np.empty(0, dtype=RECORD)
    result = np.empty(
        len(data), dtype=RECORD.descr + [("delegated", "u1"), ("feed_pickup_ns", "<u4")]
    )
    for key in RECORD.names:
        result[key] = data[key]
    result["delegated"] = data["phase"] >> 1
    result["phase"] &= 1
    result["feed_pickup_ns"] = np.where(data["kind"] == 4, data["first_wait"], 0)
    result["first_wait"][data["kind"] == 4] = 0
    return result


def to_chrome(records: np.ndarray, manifest: dict[str, Any], path: str | Path) -> None:
    if not manifest["trace"]:
        raise ValueError("expected a trace artifact")
    events = []
    for r in records:
        begin, end = int(r["t_begin"]), int(r["t_end"])
        events.append(
            dict(
                name=NAMES[int(r["kind"])],
                ph="X",
                pid=int(r["sm"]),
                tid=int(r["warp"]),
                ts=begin / 1000,
                dur=(end - begin) / 1000,
                args={k: int(r[k]) for k in records.dtype.names[2:]},
            )
        )
    Path(path).write_text(json.dumps({"traceEvents": events}))
