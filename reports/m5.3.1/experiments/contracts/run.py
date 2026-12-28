"""Rebuild the historical contract inventory from real default entry suffixes."""

import gzip
import json
import sys
from pathlib import Path

from contracts.prices import exercise
from contracts.suffix import replay
from jqbench import env


def main(root: Path) -> None:
    defaults, cases, storage = replay(root, root / "suffix")
    prices, services = exercise(root, root / "suffix")
    cases.update(prices)
    prior = Path("reports/m5.3/results/review/contracts.json")
    required = json.loads(prior.read_text())["cases"]
    if set(cases) != set(required) or len(cases) != 43:
        raise ValueError(f"contract domain {set(cases) ^ set(required)}")
    with gzip.open(root / "contracts.json.gz", "xt") as f:
        json.dump(
            dict(
                stamp=env.stamp(),
                defaults=defaults,
                cases=cases,
                services=services,
                storage=storage,
            ),
            f,
            allow_nan=False,
        )
    print(
        f"{len(defaults)} defaults, {len(cases)} contract outcomes, {len(storage)} layout controls"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
