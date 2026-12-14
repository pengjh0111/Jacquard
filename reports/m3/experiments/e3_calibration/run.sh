#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=bench${PYTHONPATH:+:$PYTHONPATH}
device=${JQ_BENCH_DEVICE:-0}
if [[ ${1:-} == claims ]]; then
    python reports/m3/experiments/e3_calibration/claims.py --device "$device" \
        --out "${JQ_RESULTS:-reports/m3/results}/claims.json"
    exit
fi
key=$(python -c 'import sys
from jacquard.spec import calibration_key, query_device
print(calibration_key(query_device(int(sys.argv[1]))))' "$device")
python -m jqcalibrate --device "$device" --groups stream,sync,step,dispatch \
    --out "calibration/$key.json"
