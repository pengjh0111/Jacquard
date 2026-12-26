#!/usr/bin/env bash
set -euo pipefail
driver=$(cd "$(dirname "$0")" && pwd)
: "${JQ_CACHE:?seed 919 data}" "${JQ_DIAG:?completed fixed arms}"
export PYTHONPATH="$PWD/reports/m5.2/experiments/main:$PWD/reports/m5.2/experiments/core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
python "$driver/traces.py" W1,W4,W5,W2
src=$JQ_DIAG
for arm in F1 F2;do
    export JQ_DIAG="$src/$arm" JQ_LAYOUT=$arm
    mkdir -p "$JQ_DIAG/data"
    if ! test -e "$JQ_DIAG/art";then ln -s "$src/art" "$JQ_DIAG/art";fi
    python reports/m5.2/experiments/core/measure_core.py
    python reports/m5.2/experiments/core/reduce.py "$JQ_DIAG" "$JQ_DIAG/$arm-core.jsonl.gz"
    python "$driver/timeline.py" "$JQ_DIAG" "$JQ_DIAG/$arm-gaps.jsonl.gz"
done
