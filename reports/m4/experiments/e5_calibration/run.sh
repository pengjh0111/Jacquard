#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=bench${PYTHONPATH:+:$PYTHONPATH}
device=${JQ_BENCH_DEVICE:-0}
key=$(python -c 'import sys
from jacquard.spec import calibration_key, query_device
print(calibration_key(query_device(int(sys.argv[1]))))' "$device")
python -m jqcalibrate --device "$device" --groups share,retention,move,reduce,launch \
    --out "calibration/$key.json"
