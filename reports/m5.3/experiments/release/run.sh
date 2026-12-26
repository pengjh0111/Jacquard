#!/usr/bin/env bash
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?one physical GPU}" "${ORIGINAL_PYTHON:?7043f76 native editable installation}" "${JQ_CACHE:?canonical data}" "${OUT:?fresh results directory}"
unset JQ_VLLM VLLM_PLUGINS
export PYTHONPATH="$PWD/bench:$PWD/tests" OMP_NUM_THREADS=2
driver=$(cd "$(dirname "$0")" && pwd)
test -z "$(git status --porcelain)"
python "$driver/compare_revisions.py" --seed 7301 --cache "$JQ_CACHE" --out "$OUT" --methods vllm-triton \
    sglang-triton-kernels sglang-triton trtllm-cutlass flashinfer torch-grouped deepgemm jq-default "$@"
python "$driver/reduce_release.py" "$OUT"
