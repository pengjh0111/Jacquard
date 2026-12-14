"""Summarize one traced launch using manifest roles and schedule order."""

from statistics import mean, median

import numpy as np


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
    kernel = manifest["kernels"][int(records["config"][0])]
    commands = {}
    for opcode in kernel["opcodes"]:
        part = records[records["kind"] == opcode["id"]]
        commands[opcode["name"]] = {
            "span_ns": _span(part),
            "duration_ns": int((part["t_end"] - part["t_begin"]).sum()),
            "records": len(part),
        }
    records = records[np.isin(records["kind"], [x["id"] for x in kernel["opcodes"]])]
    roles = {}
    for role in kernel["roles"]:
        lo, hi = role["warps"]
        part = records[(lo <= records["warp"]) & (records["warp"] < hi)]
        cycles = int(part["cycles"].sum())
        roles[role["name"]] = {
            f"wait_{key}_fraction": int(part[f"wait_{key}_cycles"].sum()) / cycles if cycles else 0
            for key in ("weight", "act", "event")
        }
        if role["kind"] == "compute":
            compute = part

    busy, last = zip(
        *(_busy(compute[compute["sm"] == sm]) for sm in range(kernel["grid"])),
        strict=True,
    )
    active = [end for end in last if end]
    return {
        **operands(compute, kernel),
        "span_ns": _span(records),
        "commands": commands,
        "roles": roles,
        "compute_busy_ns": busy,
        "imbalance": max(busy) / mean(busy),
        "tail_ns": max(active) - median(active),
    }


def operands(compute: np.ndarray, kernel: dict) -> dict:
    """Use one sample per busy WG, counting command cycles once per warp."""
    role = next(r for r in kernel["roles"] if r["kind"] == "compute")
    lo, hi = role["warps"]
    codes = {o["id"]: o["action"] for o in kernel["opcodes"]}
    main = compute[
        np.isin(compute["kind"], [i for i, a in codes.items() if a not in {"move", "end"}])
    ]
    groups = kernel["groups"]
    worker = main["sm"].astype(int) * groups + (main["warp"].astype(int) - lo) // (
        (hi - lo) // groups
    )

    def total(key):
        return np.bincount(worker, weights=main[key])

    cycles = total("cycles")
    live = cycles > 0
    weight = total("wait_weight_cycles")[live] / cycles[live]
    act = total("wait_act_cycles")[live] / cycles[live]
    steps = main[np.isin(main["kind"], [i for i, a in codes.items() if a == "step"])]
    routed = steps[
        np.isin(
            steps["line"], [line["id"] for line in kernel["lines"] if line["experts"] == "routed"]
        )
    ]
    width = np.left_shift(1, routed["variant"].astype(int))
    return dict(
        operand_wait=float(np.median(weight + act)),
        weight_wait=float(np.median(weight)),
        act_wait=float(np.median(act)),
        fill=float(routed["len"].sum() / width.sum()) if len(width) else None,
        first_expert_ns=int(routed["t_begin"].min()) if len(routed) else None,
    )
