#!/usr/bin/env bash
set -euo pipefail
: "${JQ_CACHE:?seed 919 inputs}" "${JQ_DIAG:?completed fixed arm artifacts}" "${CUDA_VISIBLE_DEVICES:?one idle GPU}"
export PYTHONPATH="$PWD/reports/m5.2/experiments/main:$PWD/reports/m5.2/experiments/core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
test -z "$(git status --porcelain)"
unset JQ_VLLM VLLM_PLUGINS
d=$(cd "$(dirname "$0")" && pwd)
python -u "$d/hot.py"
