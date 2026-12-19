"""Report bootstrap cost and measured worker completion from a device lease log."""

import argparse
import json
from pathlib import Path


def compare(plan: dict) -> dict:
    workers = [
        dict(worker=i, initial_cost=0, executed_cost=0, leases=0, finish_ns=0)
        for i in range(plan["workers"])
    ]
    origin = min((r["issue_ns"] for r in plan["leases"]), default=0)
    for lease in plan["leases"]:
        if lease["owner"] < len(workers):
            workers[lease["owner"]]["initial_cost"] += lease["cost"]
        row = workers[lease["executor"]]
        row["executed_cost"] += lease["cost"]
        row["leases"] += 1
        row["finish_ns"] = max(row["finish_ns"], lease["end_ns"] - origin)
    return dict(
        origin_ns=origin,
        workers=workers,
        migrations=sum(r["transfer_kind"] == 1 for r in plan["migrations"]),
        grants=sum(r["transfer_kind"] == 2 for r in plan["migrations"]),
        maximum_cost=max(w["initial_cost"] for w in workers),
        last_ns=max(w["finish_ns"] for w in workers),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="JSON dump_plan result excluding the output tensor")
    parser.add_argument("--out", type=Path, default=Path("schedule_report.json"))
    args = parser.parse_args()
    result = compare(json.loads(args.plan.read_text()))
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
