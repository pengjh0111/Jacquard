#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.."
: "${OUT:?new absolute output path}" "${CUDA_VISIBLE_DEVICES:?one idle device}"
mkdir "$OUT"
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/reports/m5.3.1/experiments"
python -u reports/m5.3.1/experiments/workers/build.py "$OUT"
timeout --kill-after=10s 6m python -u tests/e2e/worker_claims.py "$OUT"
