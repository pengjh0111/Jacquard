#!/usr/bin/env bash
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?one GPU}" "${JQ_DIAG:?final oracle artifacts}" "${OUT:?new scratch directory}"
export PYTHONPATH="$PWD/reports/m5.2/experiments/core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
mkdir -p "$OUT"
d=$(cd "$(dirname "$0")" && pwd)
python -u "$d/progress.py"
