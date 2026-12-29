#!/usr/bin/env bash
set -euo pipefail
exp=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
: "${CUDA_VISIBLE_DEVICES:?select one idle device}"
: "${JQ_NATIVE_ROOT:=$exp/../../..}"
cd "$JQ_NATIVE_ROOT"
export PYTHONPATH="$PWD/bench:$PWD/tests:$exp"
exec timeout --kill-after=30s 2h python -u "$exp/distribution/collect.py" "$@"
