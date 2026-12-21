#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?scratch}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}"
test -z "$(git status --porcelain)"
driver=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
nvcc -O3 -std=c++20 -arch=sm_90a -shared -Xcompiler -fPIC -Ilib -Ithird_party/cutlass/include \
    --expt-relaxed-constexpr --expt-extended-lambda "$driver/check.cu" -o "$OUT/ready.so"
PYTHONPATH="$PWD/bench" timeout 180 python "$driver/check.py"
