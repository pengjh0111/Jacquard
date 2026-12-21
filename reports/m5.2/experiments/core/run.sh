#!/usr/bin/env bash
# Run with the isolated installation of the worktree under test.
set -euo pipefail
driver=$(cd "$(dirname "$0")" && pwd)
: "${JQ_DIAG:?fresh absolute scratch directory per revision}" "${JQ_CACHE:?input directory}"
test -z "$(git status --porcelain)"
diag="$PWD/reports/m5.1/diagnosis"
export OMP_NUM_THREADS=2
export PYTHONPATH="$diag:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
export JQ_LAYOUT=${JQ_LAYOUT:-L0}
mkdir -p "$JQ_DIAG/data"
scripts/env_report.sh > "$JQ_DIAG/env.txt"
python "$diag/build.py" W1,W5,W2,W4 internal,external "$JQ_LAYOUT" prod,trace
python "$diag/instrument.py" W1,W5,W2,W4 internal,external "$JQ_LAYOUT" time
python "$driver/measure_core.py"
python "$driver/reduce.py" "$JQ_DIAG" "$JQ_DIAG/core.jsonl.gz"
python "$driver/detail.py" "$JQ_DIAG"
