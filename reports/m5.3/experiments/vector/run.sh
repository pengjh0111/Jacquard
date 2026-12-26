#!/usr/bin/env bash
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?one GPU}" "${JQ_DIAG:?compiled F1 and F2}" "${JQ_CACHE:?seed 919 inputs}"
export PYTHONPATH="$PWD/reports/m5.2/experiments/core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
timeout 1500 python -u "$(dirname "$0")/single.py"
