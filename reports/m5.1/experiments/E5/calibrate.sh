#!/bin/bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
test -z "$(git status --porcelain)"
out=${1:?choose a new output directory outside the checkout}
mkdir -p "$out"
test ! -e "$out/calibration.json"
cmake --build build --target p1_topology p6_signal p7_l2 p10_step p13_workers p14_fragments p15_service
export PYTHONPATH=bench
python -m jqcalibrate --device 0 --out "$out/calibration.json" --results "$out/raw" \
  --groups lease,control,feed,gather,strategy,reduce,step,stream,fragment,sync,launch,retention,reconf,dispatch,prologue
python reports/m5.1/experiments/E5/fits.py "$out/raw/calibration_step.json" > "$out/fits.md"
