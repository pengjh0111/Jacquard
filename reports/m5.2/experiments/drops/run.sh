#!/usr/bin/env bash
set -euo pipefail
: "${JQ_DIAG:?completed JQ_COUNTER_COMPARE withdrawals}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}" "${JQ_CACHE:?seed 919 data}"
driver=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$driver/../core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
export OMP_NUM_THREADS=2
test -z "$(git status --porcelain)"
timeout 600 python -u "$driver/check.py"
JQ_MEMCHECK=1 timeout 1500 compute-sanitizer --tool memcheck --kernel-name kne=jq_moe --error-exitcode 32 \
    --log-file "$JQ_DIAG/memcheck.log" python -u "$driver/check.py"
