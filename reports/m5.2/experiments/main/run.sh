#!/usr/bin/env bash
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?one physical GPU}" "${JQ_CACHE:?seed 919 layer cache}" "${OUT:?fresh absolute scratch directory}"
unset JQ_VLLM VLLM_PLUGINS
export PYTHONPATH="$PWD/bench:$PWD/tests" OMP_NUM_THREADS=2
test -z "$(git status --porcelain)"
python -m compare.run --cache "$JQ_CACHE" --out "$OUT" --methods vllm-triton \
    sglang-triton-kernels sglang-triton trtllm-cutlass flashinfer torch-grouped deepgemm jq-default
python "$(dirname "$0")/main_table.py" "$OUT"
