#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.."
: "${CUDA_VISIBLE_DEVICES:?one idle SM90 device}"
exp=reports/m5.3.1/experiments
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/$exp"
exec timeout --kill-after=30s "${JQ_SUITE_TIMEOUT:-2h}" python -u "$exp/placement/collect.py" "$@"
