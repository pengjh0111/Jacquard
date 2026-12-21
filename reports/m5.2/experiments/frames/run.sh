#!/usr/bin/env bash
set -euo pipefail
: "${JQ_DIAG:?core experiment scratch directory}" "${JQ_CACHE:?seed 919 inputs}"
driver=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$driver/../roles:$driver/../core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
export OMP_NUM_THREADS=2
python "$driver/sweep.py" W1,W5,W4 internal,external single prod
python "$driver/sweep.py"
