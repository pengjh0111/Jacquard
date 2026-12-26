#!/usr/bin/env bash
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?idle GPU}" "${JQ_DIAG:?scratch per revision}" "${JQ_CACHE:?seed 919 data}"
test -z "$(git status --porcelain)"
driver=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$PWD/reports/m5.2/experiments/main:$PWD/reports/m5.2/experiments/core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
bash reports/m5.2/experiments/oracle/run.sh
python "$driver/equality.py" "$1"
