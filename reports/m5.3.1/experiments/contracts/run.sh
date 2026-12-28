#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.."
: "${OUT:?fresh output path}" "${CUDA_VISIBLE_DEVICES:?one idle device}"
mkdir "$OUT"
d=reports/m5.3.1/experiments
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/$d"
python -c 'from jqbench import env; env.require_idle(0)'
python -u "$d/contracts/defaults.py" "$OUT"
python -u "$d/contracts/run.py" "$OUT"
timeout --kill-after=10s 10m python -u tests/e2e/price_controls.py "$OUT"
