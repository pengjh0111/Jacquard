#!/usr/bin/env bash
set -euo pipefail
: "${JQ_DIAG:?scratch directory}" "${JQ_CACHE:?seed 919 inputs}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}"
driver=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$driver/../roles:$driver/../core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
export OMP_NUM_THREADS=2
test -z "$(git status --porcelain)"
python reports/m5.1/diagnosis/build.py W1,W5,W4 internal,external L2 prod,trace
timeout 2700 python -u "$driver/contrast.py"
