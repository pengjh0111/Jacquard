"""Generate one explicit control experiment per workload and route source."""

import json
from pathlib import Path

from compare.workloads import SPECS


def main():
    for key in SPECS:
        folder = Path(__file__).parent / key
        folder.mkdir(exist_ok=True)
        for name, controller in (("internal", 0), ("external", 1)):
            document = {
                "schema": 7,
                "compile": {
                    "controllers": controller,
                    "dispatch": "queue",
                    "route": [
                        {
                            "end": max(json.loads(SPECS[key].read_text())["buckets"]),
                            "form": "gemv",
                            "splits": 1,
                        }
                    ],
                },
                "runtime": {
                    "phi": 0,
                    "control": {"horizon": 0},
                    "ablation": {
                        "migrate": bool(controller),
                        "strategy": "stream",
                        "mode": "compute",
                    },
                },
            }
            (folder / f"{name}.json").write_text(json.dumps(document, indent=2) + "\n")


if __name__ == "__main__":
    main()
