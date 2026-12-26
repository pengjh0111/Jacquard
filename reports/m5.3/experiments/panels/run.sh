#!/usr/bin/env bash
set -euo pipefail
: "${JQ_CACHE:?seed 919 inputs}" "${JQ_DIAG:?fresh scratch}" "${CUDA_VISIBLE_DEVICES:?one idle device}"
export PYTHONPATH="$PWD/reports/m5.2/experiments/core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
timeout 1800 python "$(dirname "$0")/panels.py"
