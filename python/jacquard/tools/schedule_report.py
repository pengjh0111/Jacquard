"""Compare device predictions with a single Engine.read_trace() NumPy capture."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .trace import RECORD


def errors(rows: list[dict]) -> dict:
    if not rows:
        return {}
    values = [abs(r["predicted_ns"] / r["actual_ns"] - 1) * 100 for r in rows]
    return dict(
        count=len(rows),
        median_ape=float(np.median(values)),
        p90_ape=float(np.percentile(values, 90)),
        worst_worker=rows[int(np.argmax(values))]["worker"],
        max_ape=max(values),
    )


def compare(records: np.ndarray, manifest: dict, schedule: dict) -> dict:
    if records.dtype != RECORD or not len(records) or len(np.unique(records["config"])) != 1:
        raise ValueError("expected one nonempty trace in the current record format")
    kernel = manifest["kernels"][int(records["config"][0])]
    entry = schedule["buckets"][str(kernel["bucket"])]
    scale = entry["derived"]["cost_unit_ns"]
    marks = {x["name"]: x["id"] for x in manifest["markers"]}
    origin = int(records["t_begin"][records["kind"] == marks["entry"]].min())
    lo, hi = next(r["warps"] for r in kernel["roles"] if r["kind"] == "compute")
    nw = (hi - lo) // kernel["groups"]
    pair = kernel["act_group"]
    steps = {o["id"] for o in kernel["opcodes"] if o["action"] == "step"}
    lines = {line["id"]: line["finish"] for line in kernel["lines"] if line["experts"] == "routed"}
    forecasts = records[records["kind"] == marks["worker_forecast"]]
    if not len(forecasts):
        return {"available": False, "reason": "equal_pages has no cost forecast"}
    bounds = []
    ends = {}
    for r in forecasts:
        worker = int(r["seq"])
        end = int(r["detail0"])
        base = int(r["detail1"])
        ends[worker] = max(end, ends.get(worker, 0))
        bounds.append(
            dict(
                worker=worker,
                phase=int(r["line"]),
                level=int(r["finish_cycles"]),
                base=base,
                assigned=end - base,
                finish=end,
            )
        )
    actual = defaultdict(int)
    commands = []
    by_group = defaultdict(list)
    for r in records[(records["warp"] >= lo) & (records["warp"] < hi)]:
        wg = (int(r["warp"]) - lo) // nw
        worker = (int(r["sm"]) * kernel["groups"] + wg) // pair
        actual[worker] = max(actual[worker], int(r["t_end"]) - origin)
        if (int(r["warp"]) - lo) % nw or r["kind"] not in steps or r["line"] not in lines:
            continue
        width = 8 * int(r["variant"])
        duration = int(r["t_end"]) - int(r["t_begin"])
        if duration <= 0:
            raise ValueError("invalid command interval")
        item = dict(
            worker=worker,
            wg=wg,
            line=lines[r["line"]],
            width=width,
            actual_ns=duration,
            predicted_ns=int(r["detail0"]) * scale,
            **{k: int(r[k]) for k in ("seq", "expert", "row", "block", "page", "pages")},
        )
        commands.append(item)
        by_group[f"{item['line']}/N{width}"].append(item)
    workers = [
        dict(worker=w, actual_ns=t, predicted_ns=ends[w] * scale) for w, t in sorted(actual.items())
    ]
    elapsed = int(records["t_end"].max()) - origin
    predicted = max(ends.values()) * scale
    return dict(
        available=True,
        commands=commands,
        workers=workers,
        bounds=bounds,
        cost_unit_ns=scale,
        makespan=dict(
            actual_ns=elapsed, predicted_ns=predicted, ape=100 * abs(predicted / elapsed - 1)
        ),
        summary={
            "workers": errors(workers),
            "commands": errors(commands),
            **{k: errors(v) for k, v in sorted(by_group.items())},
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("schedule_report.json"))
    args = parser.parse_args()
    data = compare(
        np.load(args.trace, allow_pickle=False),
        *(
            json.loads((args.artifact / name).read_text())
            for name in ("manifest.json", "schedule.json")
        ),
    )
    args.out.write_text(json.dumps(data, allow_nan=False) + "\n")
    rows = ["| Group | Count | Median APE | p90 APE | Worst worker |", "|---|---:|---:|---:|---:|"]
    for name, v in data.get("summary", {}).items():
        if v:
            rows.append(
                f"| {name} | {v['count']} | {v['median_ape']:.2f}% | {v['p90_ape']:.2f}% | "
                f"{v['worst_worker']} |"
            )
    if data["available"]:
        rows.append(f"| Makespan | 1 | {data['makespan']['ape']:.2f}% | | |")
    else:
        rows.append(f"| {data['reason']} | | | | |")
    args.out.with_suffix(".md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
