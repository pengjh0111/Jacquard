#!/usr/bin/env bash
set -euo pipefail
: "${JQ_DIAG:?native oracle artifacts}" "${JQ_CACHE:?seed 919}" "${OUT:?new scratch directory}" "${CUDA_VISIBLE_DEVICES:?one GPU}"
export PYTHONPATH="$PWD/reports/m5.2/experiments/core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
mkdir -p "$OUT"
d=$(cd "$(dirname "$0")" && pwd)
nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --export=sqlite     -o "$OUT/nodes" python -u "$d/capture.py"
python "$d/reduce.py"
