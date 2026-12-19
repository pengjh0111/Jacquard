"""Report bootstrap cost and measured worker completion from a device lease log."""

import argparse
import json
from pathlib import Path


def compare(plan: dict) -> dict:
    origin = min(w["bootstrap_ns"] for w in plan["forecasts"])
    workers = [
        dict(
            worker=i,
            **f,
            initial_cost=f["predicted_end_ns"] - f["bootstrap_ns"],
            executed_cost=0,
            leases=0,
            finish_ns=f["bootstrap_ns"] - origin,
        )
        for i, f in enumerate(plan["forecasts"])
    ]
    for lease in plan["leases"]:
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
