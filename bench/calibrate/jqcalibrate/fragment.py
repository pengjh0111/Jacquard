"""Reduce the sparse, isolated fragment service grid without filling infeasible cells."""

import statistics


def reduce_grid(rows: list[dict], sms: int) -> dict[str, float]:
    costs = {}
    for row in rows:
        if row["status"] != "ok":
            continue
        if row["active"] not in (1, sms):
            raise ValueError("fragment calibration requires one SM or the full device")
        fields = (
            row["k"],
            row["depth"],
            row["pre"],
            row["n"],
            row["s"],
            row["token"],
            row["pair"],
            row["source"],
            row["delegate"],
            int(row["active"] == sms),
        )
        key = "_".join(map(str, fields))
        if key in costs:
            raise ValueError(f"duplicate fragment probe {key}")
        costs[key] = statistics.median(row["ns"])
    return costs
