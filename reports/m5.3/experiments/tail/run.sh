#!/usr/bin/env bash
set -euo pipefail
: "${JQ_DIAG:?final oracle artifacts}" "${CUDA_VISIBLE_DEVICES:?one idle GPU}" "${JQ_CACHE:?canonical 919 and release inputs}"
export PYTHONPATH="$PWD/reports/m5.2/experiments/core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
timeout 3600 python -u "$(dirname "$0")/../tail/retest.py"
