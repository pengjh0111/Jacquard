#!/usr/bin/env bash
set -euo pipefail
exp=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "${JQ_NATIVE_ROOT:-$exp/../../..}"
: "${CUDA_VISIBLE_DEVICES:?select one idle device}"
export PYTHONPATH="$PWD/bench:$PWD/tests"
exec timeout --kill-after=30s "${JQ_SUITE_TIMEOUT:-24h}" python -u "$exp/measure.py" "$@"
