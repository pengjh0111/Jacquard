"""Decode warp trace buffers and write Chrome trace JSON."""

import json
from pathlib import Path
from typing import Any

import numpy as np

CONTROLLER = 0xFFFF
RECORD = np.dtype(
    [
        ("t_begin", "<u8"),
        ("t_end", "<u8"),
        ("sm", "<u2"),
        ("warp", "<u2"),
        ("kind", "<u2"),
        ("phase", "<u2"),
        ("seq", "<u4"),
        ("cycles", "<u4"),
        ("wait_channel_cycles", "<u4"),
        ("wait_event_cycles", "<u4"),
    ]
)


def decode_records(raw: np.ndarray, manifest: dict[str, Any]) -> np.ndarray:
    spec = manifest["kernel"]
    shards = raw.reshape(spec["grid"] * (spec["threads"] // 32), -1, RECORD.itemsize)
    records = []
    for shard in shards:
        count = int(shard[0, :4].view("<u4")[0]) & 0x7FFFFFFF
        if count:
            records.append(shard[1 : count + 1].view(RECORD).ravel())
    return np.concatenate(records) if records else np.empty(0, dtype=RECORD)


def to_chrome(records: np.ndarray, manifest: dict[str, Any], path: str | Path) -> None:
    kinds = {entry["id"]: entry for entry in manifest["task_kinds"]}
    events = []
    for record in records:
        if record["kind"] == CONTROLLER:
            phase = manifest["phases"][int(record["phase"])]
            name = phase["family"] or phase["kind"]
        else:
            kind = kinds[int(record["kind"])]
            name = kind["family"] if kind["n"] is None else f"{kind['family']}_n{kind['n']}"
        begin, end = int(record["t_begin"]), int(record["t_end"])
        ns_per_cycle = (end - begin) / int(record["cycles"])
        events.append(
            dict(
                name=name,
                ph="X",
                ts=begin / 1000,
                dur=(end - begin) / 1000,
                pid=int(record["sm"]),
                tid=int(record["warp"]),
                args={
                    "wait_channel_ns": int(record["wait_channel_cycles"]) * ns_per_cycle,
                    "wait_event_ns": int(record["wait_event_cycles"]) * ns_per_cycle,
                },
            )
        )
    Path(path).write_text(json.dumps({"traceEvents": events, "displayTimeUnit": "ns"}))
