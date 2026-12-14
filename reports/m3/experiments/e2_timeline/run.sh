#!/usr/bin/env bash
set -euo pipefail
out=${JQ_RESULTS:-reports/m3/results}
mkdir -p "$out"
PYTHONPATH=bench${PYTHONPATH:+:$PYTHONPATH} python reports/m3/experiments/e2_timeline/measure.py \
    --device "${JQ_BENCH_DEVICE:-0}" --out "$out/e2_timeline.json"
