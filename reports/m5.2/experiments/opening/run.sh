#!/usr/bin/env bash
set -euo pipefail
: "${JQ_DIAG:?completed core capture}" "${JQ_CACHE:?seed 919 inputs}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}"
driver=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$driver/../core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
export OMP_NUM_THREADS=2
test -z "$(git status --porcelain)"
timeout 1200 python -u "$driver/prefixes.py"
