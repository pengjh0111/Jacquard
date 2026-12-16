"""Decode warp trace buffers and write Chrome trace JSON."""

import json
from pathlib import Path
from typing import Any

import numpy as np

RECORD = np.dtype(
    [
        ("t_begin", "<u8"),
        ("t_end", "<u8"),
        ("sm", "<u2"),
        ("warp", "<u2"),
        ("kind", "<u2"),
        ("variant", "u1"),
        ("config", "u1"),
        ("seq", "<u2"),
        ("line", "<u2"),
        ("cycles", "<u4"),
        ("wait_weight_cycles", "<u4"),
        ("wait_act_cycles", "<u4"),
        ("wait_event_cycles", "<u4"),
        ("len", "<u2"),
        ("dispatch_cycles", "<u2"),
        ("expert", "<u2"),
        ("row", "<u2"),
        ("block", "<u2"),
        ("page", "<u2"),
        ("pages", "<u2"),
        ("flags", "<u2"),
        ("finish_cycles", "<u4"),
        ("detail0", "<u4"),
        ("detail1", "<u4"),
    ]
)


def decode_records(raw: np.ndarray, manifest: dict[str, Any]) -> np.ndarray:
    shards = raw.reshape(-1, manifest["records_per_warp"] + 1, RECORD.itemsize)
    records = []
    for shard in shards:
        count = int(shard[0, :4].view("<u4")[0])
        if count & 0x80000000:
            raise ValueError("trace buffer overflow, raise trace.records_per_warp")
        if count:
            records.append(shard[1 : count + 1].view(RECORD).ravel())
    return np.concatenate(records) if records else np.empty(0, dtype=RECORD)


def to_chrome(records: np.ndarray, manifest: dict[str, Any], path: str | Path) -> None:
    labels = [
        {entry["id"]: entry["name"] for entry in kernel["opcodes"] + manifest["markers"]}
        for kernel in manifest["kernels"]
    ]
    events = []
    for record in records:
        name = labels[int(record["config"])][int(record["kind"])]
        if units := int(record["variant"]):
            name += f"_n{8 * units}"
        begin, end = int(record["t_begin"]), int(record["t_end"])
        ns_per_cycle = (end - begin) / int(record["cycles"])
        if name == "worker_forecast":
            extra = {"base": int(record["detail1"]), "level": int(record["finish_cycles"])}
        elif name == "claim_ticket":
            extra = {"ticket": int(record["detail0"])}
        elif record["warp"] >= next(
            r["warps"][0]
            for r in manifest["kernels"][int(record["config"])]["roles"]
            if r["kind"] == "compute"
        ):
            extra = {"prediction": int(record["detail0"])}
        else:
            extra = {
                "empty_poll_cycles": int(record["detail0"]),
                "event_poll_cycles": int(record["detail1"]),
            }
        events.append(
            dict(
                name=name,
                ph="X",
                ts=begin / 1000,
                dur=(end - begin) / 1000,
                pid=int(record["sm"]),
                tid=int(record["warp"]),
                args={
                    "line": int(record["line"]),
                    **{
                        k: int(record[k])
                        for k in ("expert", "row", "block", "page", "pages", "flags")
                    },
                    **extra,
                    "finish_ns": 0
                    if name == "worker_forecast"
                    else int(record["finish_cycles"]) * ns_per_cycle,
                    "len": int(record["len"]),
                    "wait_weight_ns": int(record["wait_weight_cycles"]) * ns_per_cycle,
                    "wait_act_ns": int(record["wait_act_cycles"]) * ns_per_cycle,
                    "wait_event_ns": int(record["wait_event_cycles"]) * ns_per_cycle,
                },
            )
        )
    Path(path).write_text(json.dumps({"traceEvents": events, "displayTimeUnit": "ns"}))
