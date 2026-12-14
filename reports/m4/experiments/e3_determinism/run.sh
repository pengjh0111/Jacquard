#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=bench${PYTHONPATH:+:$PYTHONPATH}
python reports/m4/experiments/e3_determinism/measure.py --device "${JQ_BENCH_DEVICE:-0}" --out "${JQ_RESULTS:-reports/m4/results}/e3_determinism.json" "$@"
