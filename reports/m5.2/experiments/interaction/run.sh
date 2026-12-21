#!/usr/bin/env bash
set -euo pipefail
: "${JQ_DIAG:?supply scratch}" "${JQ_CACHE:?seed 919 inputs}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}"
driver=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$driver/../frames:$driver/../roles:$driver/../core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
export OMP_NUM_THREADS=2
test -z "$(git status --porcelain)"
python "$driver/cross.py" W1,W5 external fixedone prod
timeout 1800 python -u "$driver/cross.py"
