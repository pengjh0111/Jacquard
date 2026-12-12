"""Summarize one traced launch using manifest roles and schedule order."""

from statistics import mean, median

import numpy as np
from jacquard.tools.trace import CONTROLLER


def _span(records):
    return int(records["t_end"].max() - records["t_begin"].min()) if len(records) else 0


def _busy(records):
    """Measure the union of compute intervals on one SM."""
    busy = last = 0
    for row in records[records["t_begin"].argsort()]:
        begin, end = int(row["t_begin"]), int(row["t_end"])
        busy += max(0, end - max(begin, last))
        last = max(last, end)
    return busy, last


def summarize(records: np.ndarray, manifest: dict) -> dict:
    controller = records["kind"] == CONTROLLER
    phases = []
    for phase in manifest["phases"]:
        current = records["phase"] == phase["index"]
        submission = records[current & controller]
        tasks = submission if phase["kind"] == "plan" else records[current & ~controller]
        phases.append(
            {
                "name": phase["family"] or phase["kind"],
                "span_ns": _span(tasks),
                "task_ns": int((tasks["t_end"] - tasks["t_begin"]).sum()),
                "submission_ns": _span(submission),
            }
        )

    roles = {}
    for role in manifest["roles"]:
        if role["kind"] == "idle":
            continue
        lo, hi = role["warps"]
        part = records[(lo <= records["warp"]) & (records["warp"] < hi)]
        cycles = int(part["cycles"].sum())
        roles[role["name"]] = {
            f"wait_{key}_fraction": int(part[f"wait_{key}_cycles"].sum()) / cycles if cycles else 0
            for key in ("channel", "event")
        }
        if role["kind"] == "compute":
            compute = part

    busy, last = zip(
        *(_busy(compute[compute["sm"] == sm]) for sm in range(manifest["kernel"]["grid"])),
        strict=True,
    )
    active = [end for end in last if end]
    return {
        "span_ns": _span(records),
        "phases": phases,
        "roles": roles,
        "compute_busy_ns": busy,
        "imbalance": max(busy) / mean(busy),
        "tail_ns": max(active) - median(active),
    }
