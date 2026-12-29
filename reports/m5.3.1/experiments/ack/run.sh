#!/usr/bin/env bash
set -euo pipefail
exp=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "${JQ_NATIVE_ROOT:-$exp/../../..}"
: "${CUDA_VISIBLE_DEVICES:?one idle SM90 device}"
export PYTHONPATH="$PWD/bench:$PWD/tests:$exp"
exec timeout --kill-after=30s "${JQ_SUITE_TIMEOUT:-2h}" python -u "$exp/ack/collect.py" "$@"
