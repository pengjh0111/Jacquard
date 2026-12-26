#!/usr/bin/env bash
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?one GPU}" "${JQ_DIAG:?compiled fixed arms}" "${JQ_CACHE:?canonical data}"
export PYTHONPATH="$PWD/reports/m5.2/experiments/core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
d=$(cd "$(dirname "$0")" && pwd)
python "$d/early.py"
timeout 1800 python "$d/../sweep/trials.py" early F1
