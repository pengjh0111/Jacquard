#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.."
: "${OUT:?new absolute output path}" "${CUDA_VISIBLE_DEVICES:?one idle device}"
mkdir "$OUT"
export PYTHONPATH="$PWD/bench:$PWD/tests"
python -u reports/m5.3.1/experiments/typed/lower.py "$OUT"
timeout --kill-after=10s 10m python -u tests/e2e/typed_access.py "$OUT"
