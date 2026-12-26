#!/usr/bin/env bash
set -euo pipefail
driver=$(cd "$(dirname "$0")" && pwd)
: "${JQ_CACHE:?seed 919 data}" "${JQ_DIAG:?fresh per revision}" "${CUDA_VISIBLE_DEVICES:?one idle GPU}"
export PYTHONPATH="$PWD/reports/m5.2/experiments/main:$PWD/reports/m5.2/experiments/core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
test -z "$(git status --porcelain)"
mkdir -p "$JQ_DIAG"
case "$1" in
    base)
        bash reports/m5.2/experiments/oracle/run.sh
        python "$driver/baseline.py"
        bash reports/m5.2/experiments/core/run.sh
        python "$driver/peer.py"
        ;;
    fixed)
        python "$driver/compile_arms.py" W1,W4,W5,W2,W3
        python "$driver/run_arms.py" 2
        python "$driver/frozen.py"
        ;;
    *) exit 2 ;;
esac
