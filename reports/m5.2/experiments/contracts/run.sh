#!/usr/bin/env bash
set -euo pipefail
: "${JQ_DIAG:?a scratch directory}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}"
driver=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$PWD/bench:$PWD/tests"
export OMP_NUM_THREADS=2
test -z "$(git status --porcelain)"
mkdir -p "$JQ_DIAG"
ulimit -c 0
timeout 600 python "$driver/validate.py"
