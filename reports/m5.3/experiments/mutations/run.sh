#!/usr/bin/env bash
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?one physical GPU}" "${JQ_DIAG:?fresh scratch}" "${JQ_CACHE:?seed 919}"
export PYTHONPATH="$PWD/reports/m5.2/experiments/core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
python "$(dirname "$0")/verify.py"
python "$(dirname "$0")/access.py"
