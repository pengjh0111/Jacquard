#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
: "${CUDA_VISIBLE_DEVICES:?select one idle device}" "${R53_PYTHON:?native reference}" "${SGLANG_PYTHON:?installed peer}"
export PYTHONPATH="$PWD/bench:$PWD/tests"
exec timeout --kill-after=30s "${JQ_SUITE_TIMEOUT:-24h}" python -u reports/m5.3.1/experiments/measure.py "$@"
