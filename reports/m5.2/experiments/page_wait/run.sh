#!/usr/bin/env bash
set -euo pipefail
: "${JQ_DIAG:?completed token_pair experiment}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}" "${JQ_CACHE:?seed 919 data}"
driver=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$driver/../core:$driver/../sweep:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
export OMP_NUM_THREADS=2
test -z "$(git status --porcelain)"
timeout 2700 python -u "$driver/segments.py"
