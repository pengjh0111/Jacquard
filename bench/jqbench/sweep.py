"""Compare policy configurations under the same traffic and routing assumptions."""

import argparse
import json
import os
from pathlib import Path
from statistics import geometric_mean

from jacquard import MoESpec

from . import bandwidth, latency


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", required=True, type=Path)
    parser.add_argument("--device", type=int, default=os.getenv("JQ_BENCH_DEVICE", "0"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = latency.start(args.device)
    grid = json.loads(args.grid.read_text())
    spec = MoESpec.from_json(grid["spec"])
    bw = bandwidth.measure(args.device)
    rows = []
    cases = {}
    for name, overrides in grid["configs"].items():
        for dist in grid["routings"]:
            run = latency.measure(spec, grid["mode"], grid["buckets"], dist, overrides, bw)
            for row in run["rows"]:
                bucket = row["bucket"]
                layers = run["config"]["layers"][str(bucket)]
                rows.append(dict(row, config=name, routing=dist, layers=layers))
                cases.setdefault((dist, bucket), {})[name] = row["latency_us"]["median"]

    best = []
    ratios = {name: [] for name in grid["configs"]}
    for (dist, bucket), times in cases.items():
        winner = min(times, key=times.get)
        best.append(dict(routing=dist, bucket=bucket, config=winner, median_us=times[winner]))
        for name, value in times.items():
            ratios[name].append(value / times[winner])
    means = {name: geometric_mean(values) for name, values in ratios.items()}
    single = min(means, key=means.get)
    result.update(
        bandwidth_Bps=bw,
        grid=grid,
        rows=rows,
        best=best,
        geometric_ratios=means,
        best_single=single,
        oracle_gap=means[single] - 1,
    )
    latency.write(args.out, result)


if __name__ == "__main__":
    main()
