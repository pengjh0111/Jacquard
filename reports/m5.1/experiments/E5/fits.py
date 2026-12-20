"""Evaluate the end-point fit on all three lengths, including a held-out midpoint."""

import json
import sys
from pathlib import Path
from statistics import mean


def fit(row):
    short, long = row["short_pages"], row["long_pages"]
    points = [
        (length, v)
        for length, name in [(short, "short"), ((short + long) // 2, "mid"), (long, "long")]
        for v in row["samples_" + name]
    ]
    center = mean(t for _, t in points)
    slope, intercept = row["page_ns"]["median"], row["command_ns"]["median"]
    sst = sum((t - center) ** 2 for _, t in points)
    errors = [t - (intercept + n * slope) for n, t in points]
    return 1 - sum(e * e for e in errors) / sst


def main(path):
    data = json.loads(path.read_text())
    print(f"Measured at `{data['stamp']['commit']}` with dirty={data['stamp']['dirty']}.")
    print()
    print("| Family | N | S | PageK | Inflight | ns/page | Fixed ns | R² |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in data["rows"]:
        params = row["args"]
        family = "token" if params["n"] >= 128 else "row"
        values = [
            family,
            *(params[k] for k in ("n", "s", "page", "inflight")),
            round(row["page_ns"]["median"], 2),
            round(row["command_ns"]["median"], 2),
            round(fit(row), 5),
        ]
        print("| " + " | ".join(map(str, values)) + " |")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
