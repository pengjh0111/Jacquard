#!/usr/bin/env bash
set -euo pipefail
exp=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
: "${CUDA_VISIBLE_DEVICES:?select one idle device}"
cd -- "${JQ_NATIVE_ROOT:-$exp/../../..}"
export PYTHONPATH="$PWD/bench:$exp" JQ_TEST_DEVICE=cuda:0
exec timeout --kill-after=10s 20m python -u "$exp/page_reuse/observe.py" "$@"
