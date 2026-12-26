#!/usr/bin/env bash
set -euo pipefail
driver=$(cd "$(dirname "$0")" && pwd)
: "${JQ_DIAG:?scratch directory}" "${CUDA_VISIBLE_DEVICES:?one idle device}"
test -z "$(git status --porcelain)"
nvcc --generate-code=arch=compute_90a,code=sm_90a -O3 -std=c++20 -Xptxas=-v --shared -Xcompiler=-fPIC --expt-relaxed-constexpr --expt-extended-lambda -Ilib -Ithird_party/cutlass/include "$driver/project.cu" -lcuda -o "$JQ_DIAG/project.so" 2>"$JQ_DIAG/few-ptxas.log"
! grep -E 'C75(07|08|09|10|15)' "$JQ_DIAG/few-ptxas.log"
PYTHONPATH="$PWD/bench" python "$driver/probe.py"
