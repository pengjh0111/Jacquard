#!/usr/bin/env bash
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?one GPU}" "${JQ_DIAG:?oracle output directory}" "${JQ_CACHE:?canonical data}"
export PYTHONPATH="$PWD/reports/m5.2/experiments/core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
d=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$d/../sweep:$PYTHONPATH"
timeout 1600 python -u "$d/restricted.py"
