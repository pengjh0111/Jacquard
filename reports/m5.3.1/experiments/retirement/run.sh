#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "${JQ_NATIVE_ROOT:-$here/../../../..}"
: "${CUDA_VISIBLE_DEVICES:?select one idle device}"
export PYTHONPATH="$PWD/bench:$PWD/reports/m5.3.1/experiments" JQ_TEST_DEVICE=cuda:0
exec timeout --kill-after=15s 40m python -u "$here/collect.py" "$@"
