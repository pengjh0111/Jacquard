#!/usr/bin/env bash
set -euo pipefail
: "${JQ_DIAG:?directory containing final oracle artifacts}" "${PREVIOUS:?initial native oracle}" "${JQ_CACHE:?canonical data}" "${CUDA_VISIBLE_DEVICES:?one GPU}"
export PYTHONPATH="$PWD/reports/m5.2/experiments/main:$PWD/reports/m5.2/experiments/core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
test -z "$(git status --porcelain)"
d=$(cd "$(dirname "$0")" && pwd)
python "$d/hotspots.py"
timeout 1500 python -u "$d/runtime.py"
JQ_MEMCHECK=1 timeout 1500 compute-sanitizer --tool memcheck --kernel-name kne=jq_moe --error-exitcode 32 \
    --log-file "$JQ_DIAG/memcheck.log" python reports/m5.2/experiments/drops/check.py
