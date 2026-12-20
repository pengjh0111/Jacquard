#!/usr/bin/env bash
# Run both versions on the same visible device without changing clocks.
set -euo pipefail
test -z "$(git status --porcelain)"
export PYTHONPATH=bench
folder=${JQ_RESULTS:?Out-of-tree result directory}
mkdir -p "$folder/E1"
scripts/env_report.sh >"$folder/env.txt"
(
  export PATH="${JQ_M46_ENV:?Path to the reference virtual environment}/bin:$PATH"
  export JQ_RESULTS="$folder/E1"
  bash "$(dirname "$0")/reference.sh"
)
python -m compare.run --cache "${JQ_CACHE:?Input cache}" --out "$folder/E1/current" \
  --methods vllm-triton sglang-triton-kernels sglang-triton trtllm-cutlass \
            flashinfer torch-grouped deepgemm jq-default
