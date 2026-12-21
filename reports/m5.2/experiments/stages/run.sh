#!/usr/bin/env bash
set -euo pipefail
: "${JQ_DIAG:?completed final core experiment}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}"
test -z "$(git status --porcelain)"
driver=$(cd "$(dirname "$0")" && pwd)
nvcc -O3 -std=c++20 --generate-code=arch=compute_90a,code=sm_90a -Ilib -Ithird_party/cutlass/include -Ibench/probe \
    --expt-relaxed-constexpr --expt-extended-lambda -Xptxas=-v "$driver/stages.cu" -lcuda -o "$JQ_DIAG/stages"
PYTHONPATH="$PWD/bench" python "$driver/freeze.py"
