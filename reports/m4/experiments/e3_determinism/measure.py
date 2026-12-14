"""Extract exact repeatability outcomes from the clean test run."""

import argparse
import os
import re
from pathlib import Path

from jqbench import latency


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--log", type=Path, default=os.environ.get("JQ_CHECK_LOG", "reports/m4/check.log")
    )
    args = parser.parse_args()
    result = latency.start(args.device)
    text = args.log.read_text()
    result["source"] = text.splitlines()[0]
    result["outcomes"] = re.findall(
        r"^(PASSED|FAILED|SKIPPED|ERROR) tests/e2e/test_mechanisms.py::(test_forced_\S+)",
        text,
        re.M,
    )
    if not result["outcomes"]:
        raise ValueError("check log must include individual outcomes (PYTEST_ADDOPTS=-rA)")
    latency.write(args.out, result)


if __name__ == "__main__":
    main()
