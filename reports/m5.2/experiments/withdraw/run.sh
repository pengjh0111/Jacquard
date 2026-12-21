#!/usr/bin/env bash
set -euo pipefail
: "${JQ_DIAG:?completed core experiment}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}" "${JQ_CACHE:?seed 919 data}"
driver=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$driver/../core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
export OMP_NUM_THREADS=2
test -z "$(git status --porcelain)"
timeout 1800 python -u "$driver/measure_withdrawals.py"
