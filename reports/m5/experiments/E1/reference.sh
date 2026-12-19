#!/usr/bin/env bash
set -euo pipefail
cd "${JQ_M46_TREE:?Set the path to the reference worktree}"
test "$(git rev-parse HEAD)" = "$(git rev-parse 0df8dd6)"
test -z "$(git status --porcelain)"
export PYTHONPATH=bench
python -I - <<'PY'
import sys
from pathlib import Path
import jacquard as jq

assert Path(jq.__file__).resolve().is_relative_to(Path.cwd())
assert jq.driver.package_dir().is_relative_to(Path(sys.prefix))
PY
out="${JQ_RESULTS:?Set an out-of-tree results directory}/reference"
mkdir -p "$out"
scripts/env_report.sh >"$out/env.txt"
python -m compare.run --cache "${JQ_CACHE:?Set the input cache}" --out "$out" --methods jq-default
python reports/m4.6/experiments/compare/profile_cases.py --cache "$JQ_CACHE" --out "$out" --workloads W1 W5
