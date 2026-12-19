"""Validate a full clean reference collection and join separately timed A0 traces."""

import csv
import json
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LENGTHS = [1, 2, 3, 4, 8, 16, 24, 32, 64, 128, 200, 256, 512, 700, 1024]
ROUTES = ["natural", "uniform", "zipf:1.2", "hot:8"]


def check(data: dict, gpu: dict) -> None:
    stamp = data["stamp"]
    assert stamp["commit"] == "0df8dd65f0442119b30ae3bd98ab5735eaca99c6"
    assert data["seed"] == 919 and stamp["gpu"] == gpu
    assert not stamp["dirty"] and not gpu["other_processes"]


def save(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as table:
        writer = csv.DictWriter(table, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    folder = ROOT / "reference"
    env = json.loads((folder / "env.json").read_text())["stamp"]
    latency, a0 = {}, []
    for file in sorted(folder.glob("W*.json")):
        data = json.loads(file.read_text())
        check(data, env["gpu"])
        assert data["stamp"]["uuid"] == env["uuid"]
        assert {r["tokens"] for r in data["admission"]["jq-default"]} == {8, 64}
        for row in data["rows"]:
            key = data["workload"], row["dist"], row["b"]
            assert key not in latency
            if row["dist"] == "natural":
                assert row["checks"]["jq-default"]["legal"] >= 0.999
            last = row["attempts"][-1]
            method = last["results"]["jq-default"]
            assert method["graph"] and method["median"] > 0
            latency[key] = dict(
                workload=key[0],
                route=key[1],
                b=key[2],
                median_us=method["median"],
                p90_us=method["p90"],
                attempts=len(row["attempts"]),
                drift=int(bool(last["drift"])),
                weight_bytes=row["traffic"]["weight_bytes"],
            )
    assert latency.keys() == set(product(["W1", "W2", "W3", "W4", "W5"], ROUTES, LENGTHS))
    for workload in ["W1", "W5"]:
        meta, *rows = map(
            json.loads, (ROOT.parent / "E2" / f"{workload}_trace.jsonl").read_text().splitlines()
        )
        check(meta, env["gpu"])
        traces = {(r["dist"], r["b"]): r for r in rows}
        assert len(rows) == len(traces) and traces.keys() == set(product(ROUTES, LENGTHS))
        for route, b in product(["natural", "zipf:1.2", "hot:8"], [1, 4, 16, 64, 256, 1024]):
            trace = traces[route, b]
            a0.append(
                dict(
                    **latency[workload, route, b],
                    **{
                        k: trace[k]
                        for k in [
                            "tail_ns",
                            "span_ns",
                            "weight_wait",
                            "act_wait",
                            "event_wait",
                            "plan_ns",
                            "first_expert_ns",
                        ]
                    },
                    tail_fraction=trace["tail_ns"] / trace["span_ns"],
                )
            )
    save(ROOT / "reference.csv", list(latency.values()))
    save(ROOT.parent / "E2" / "A0.csv", a0)
    for row in latency.values():
        if row["drift"]:
            print("Persistent drift", row["workload"], row["route"], row["b"])
    print(len(latency), "timings and", len(a0), "A0 cases")


if __name__ == "__main__":
    main()
