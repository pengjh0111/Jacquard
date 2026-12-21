#!/bin/bash
# Collect the controller and register service on the final code revision.
set -euo pipefail
out="${JQ_RESULTS:?Out-of-tree results directory}/E3"
test -z "$(git status --porcelain)"
mkdir -p "$out"
cmake --build build --target p13_workers
PYTHONPATH=bench python -m jqcalibrate --device 0 --groups control,reconf \
  --out "$out/services.json" --results "$out"
