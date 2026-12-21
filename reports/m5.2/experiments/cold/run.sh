#!/usr/bin/env bash
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?one GPU}" "${OUT:?new output directory}" "${JQ_CACHE:?seed 919 dataset}"
test -z "$(git status --porcelain)"
driver=$(cd "$(dirname "$0")" && pwd)
export XDG_CACHE_HOME="$OUT/measurement" OMP_NUM_THREADS=2
export PYTHONPATH="$driver/../core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
export JQ_DIAG="$OUT"
PYTHONPATH="$PWD/bench" python -m jqcalibrate --device 0 --out "$OUT/calibration.json" --results "$OUT/raw" \
 --groups lease,control,feed,gather,strategy,reduce,step,stream,fragment,sync,launch,retention,reconf,tail,exit,concurrency,dispatch,prologue
XDG_CACHE_HOME="$OUT/validation" python "$driver/validate.py"
python "$driver/archive.py" "$OUT"
