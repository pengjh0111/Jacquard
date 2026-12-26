#!/usr/bin/env bash
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?one GPU}" "${JQ_DIAG:?revision scratch}" "${JQ_CACHE:?seed 919 data}" "${CACHE_CHECK:?shared exact-match cache}"
driver=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/reports/m5.1/diagnosis:$PWD/reports/m5.1/experiments/E2"
test -z "$(git status --porcelain)"
mkdir -p "$JQ_DIAG"
bash reports/m5.2/experiments/oracle/run.sh
python "$driver/cache.py" "$1"
python "$driver/audit.py" "$1"
