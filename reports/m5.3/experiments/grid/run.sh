#!/usr/bin/env bash
set -euo pipefail
: "${JQ_CACHE:?canonical inputs}" "${JQ_DIAG:?cooperation scratch directory}" "${CUDA_VISIBLE_DEVICES:?idle GPU}"
d=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$d/../sweep:$PWD/reports/m5.2/experiments/core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
python reports/m5.1/diagnosis/build.py W1,W5,W4 internal L0,L2 prod
timeout 2400 python -u "$d/grid.py"
