"""Reduce the sparse, isolated fragment service grid without filling infeasible cells."""

import json
import statistics
from pathlib import Path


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


def import_e0(source: Path, dest: Path) -> None:
    record = json.loads(source.read_text())
    data = json.loads(dest.read_text())
    device = data["device"]
    if (
        record["dirty"]
        or record["device"]["name"] != device["name"]
        or record["device"]["sms"] != device["num_sms"]
    ):
        raise ValueError("E0 needs a clean measurement for the calibration device")
    data["groups"]["fragment"] = reduce_grid(record["rows"], device["num_sms"])
    data["stamps"]["fragment"] = {k: record[k] for k in ("command", "dirty", "commit")}
    dest.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
