#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=bench${PYTHONPATH:+:$PYTHONPATH}
out=${JQ_RESULTS:-reports/m4/results}
device=${JQ_BENCH_DEVICE:-0}
dir=reports/m4/experiments/e1_mechanisms
if [[ ${1:-} == activation ]]; then
    python "$dir/activation.py" --device "$device" --out "$out/e1_activation.json"
else
    python "$dir/measure.py" --device "$device" --out "$out/e1_mechanisms.json"
fi
