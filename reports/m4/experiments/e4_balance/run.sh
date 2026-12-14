#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=bench${PYTHONPATH:+:$PYTHONPATH}
python reports/m4/experiments/e4_balance/measure.py --device "${JQ_BENCH_DEVICE:-0}" --out "${JQ_RESULTS:-reports/m4/results}/e4_balance.json" "$@"
