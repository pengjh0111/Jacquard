#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.."
: "${CUDA_VISIBLE_DEVICES:?select one idle device}"
exp=reports/m5.3.1/experiments
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/$exp"
exec timeout --kill-after=30s "${JQ_SUITE_TIMEOUT:-12h}" python -u "$exp/peers/collect.py" "$@"
