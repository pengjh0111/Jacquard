#!/usr/bin/env bash
set -euo pipefail
: "${JQ_CACHE:?seed 919 inputs}" "${JQ_DIAG:?revision scratch}" "${CUDA_VISIBLE_DEVICES:?one idle device}"
export PYTHONPATH="$PWD/reports/m5.2/experiments/core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
python reports/m5.1/diagnosis/build.py W1,W5,W4 internal,external L2 prod,trace
timeout 2400 python "$(dirname "$0")/contrast.py"
