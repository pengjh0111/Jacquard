#!/usr/bin/env bash
# Two separate installations. PREVIOUS points at the scratch directory populated by "before".
set -euo pipefail
: "${JQ_DIAG:?scratch}" "${JQ_CACHE:?seed 919 data}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}"
driver=$(cd "$(dirname "$0")" && pwd)
export OMP_NUM_THREADS=2
export PYTHONPATH="$driver/../main:$driver/../core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
test -z "$(git status --porcelain)"
mkdir -p "$JQ_DIAG/comparison"
if [[ "$1" == before ]]; then
    test "$(git rev-parse --short=7 HEAD)" = 76c16aa
    python reports/m5.1/diagnosis/build.py W1,W2,W3,W4,W5 internal,external L0 prod
else
    : "${PREVIOUS:?previous scratch}"
    test "$1" = after
    python "$driver/bitwise.py" build
fi
timeout 1800 python "$driver/bitwise.py" "$1"
