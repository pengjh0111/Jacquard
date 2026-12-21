#!/usr/bin/env bash
set -euo pipefail
: "${JQ_DIAG:?scratch}" "${JQ_CACHE:?seed 919 data}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}"
driver=$(cd "$(dirname "$0")" && pwd)
export OMP_NUM_THREADS=2
export PYTHONPATH="$driver/../core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
test -z "$(git status --porcelain)"
mkdir -p "$JQ_DIAG"
python "$driver/sweep.py" build
python "$driver/sweep.py" measure
