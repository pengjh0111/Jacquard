"""Compare separate probe runs to the compiler's installed cost model."""

import argparse
import json
import subprocess
import tempfile
from itertools import product
from pathlib import Path

import numpy as np
from calibrate.jqcalibrate import REPS, Session
from jqbench import latency


def predict(device: dict, queries: list[str]) -> dict[str, float]:
    key = device["key"]
    with tempfile.TemporaryDirectory() as tmp:
        info = Path(tmp) / "device.json"
        info.write_text(json.dumps({k: v for k, v in device.items() if k != "key"}))
        result = subprocess.check_output(
            [
                "build/compiler/tools/jq-opt/jq-opt",
                f"--jq-attach-specs=target=targets/sm90a.yaml device={info} "
                "policy=compiler/config/policy.yaml ops=build/lib/ops.json "
                f"calibration=calibration/{key}.json",
                "--jq-test-cost-model",
                "-o",
                "/dev/null",
            ],
            text=True,
            input="module attributes {jq.queries=" + json.dumps(queries) + "} {}",
        )
    return {k: float(v) for k, v in (line.split(" = ") for line in result.splitlines())}


def samples(session: Session) -> list[dict]:
    paths = {"cta": 2, "cluster": 3, "global": 5}
    grid = [dict(path=path, n=n) for path, n in product(paths.values(), [8, 32, 128])]
    moves = session.run("p4_state_move", grid)
    rows = []
    for (name, n), point in zip(product(paths, [8, 32, 128]), moves, strict=True):
        rows.append(dict(query=f"move {name} {n * 256}", actual_ns=point["latency_ns"]["median"]))
    mechanisms = {"push": 1, "slots": 6}
    grid = [dict(r=r, p=p, n=n) for r, p, n in product(mechanisms.values(), [2, 3, 8], [8, 64])]
    reductions = session.run("p5_reduce", grid)
    for (key, p, n), point in zip(product(mechanisms, [2, 3, 8], [8, 64]), reductions, strict=True):
        rows.append(dict(query=f"reduce {key} {p} {n * 256}", actual_ns=point["last_ns"]["median"]))
    sizes = [512, 1024, 4096]
    delays = [0, 28, 85]
    hints = session.run(
        "p7_l2",
        [
            dict(test="L1", mode=2, policy=5, bg=1, kb=size, us=delay, reverse=1)
            for size, delay in product(sizes, delays)
        ],
    )
    for (size, delay), point in zip(product(sizes, delays), hints, strict=True):
        ages = np.asarray(point["ages"]).reshape(REPS, -1)
        ns = np.asarray(point["samples"]).reshape(ages.shape)
        # Match the model's age range. The issue span ends before any wait for the second reader.
        use = ages <= 200000
        age = int(ages[use].mean())
        rows.append(
            dict(
                query=f"retention prefetch {size * 1024} {age}",
                delay_us=delay,
                pages=int(use.sum()),
                actual_ns=float(ns[use].mean()),
                prefetch_issue_ns_per_page=point["reader_span_ns"]["median"] / ages.shape[1],
            )
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = latency.start(args.device)
    session = Session(args.device)
    rows = samples(session)
    costs = predict(session.device, ["first hbm", "first l2", *(r["query"] for r in rows)])
    for row in rows:
        estimate = costs[row["query"]]
        if row["query"].startswith("retention "):
            row["hit_probability"] = estimate
            estimate = estimate * costs["first l2"] + (1 - estimate) * costs["first hbm"]
        row.update(predicted_ns=estimate, ratio=row["actual_ns"] / estimate)
    result.update(probes=session.probes, costs=costs, rows=rows)
    latency.write(args.out, result)


if __name__ == "__main__":
    main()
