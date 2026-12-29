#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${CUDA_VISIBLE_DEVICES:?select one idle device}" "${JQ_NATIVE_ROOT:?set the native checkout}"
cd -- "$JQ_NATIVE_ROOT"
export JQ_TEST_DEVICE=cuda:0 PYTHONPATH="$PWD/bench:$PWD/tests:$here/.."
exec timeout --kill-after=10s 20m python -u "$here/measure.py" "$@"
