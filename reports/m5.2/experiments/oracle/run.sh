#!/usr/bin/env bash
set -euo pipefail
: "${JQ_DIAG:?scratch}" "${JQ_CACHE:?seed 919 data}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}"
driver=$(cd "$(dirname "$0")" && pwd)
export OMP_NUM_THREADS=2
export PYTHONPATH="$driver/../main:$driver/../core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
test -z "$(git status --porcelain)"
python reports/m5.1/diagnosis/build.py W1,W2,W3,W4,W5 internal,external L0 prod
python "$driver/check.py"
