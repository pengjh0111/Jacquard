#!/usr/bin/env bash
# Use the WP11a collector to create the initial schema 4 file. It builds
# worker kernels independently of schema 4 prices.
set -euo pipefail
cd "${JQ_COLLECTOR:?Path to clean WP11a worktree}"
test -z "$(git status --porcelain)"
export PYTHONPATH=bench
out=${JQ_RESULTS:?Out-of-tree calibration directory}
mkdir -p "$out"
test ! -e "$out/device.json"
python -m jqcalibrate --groups pool,lease,strategy,control,reconf,reduce,stream,step,sync,retention,launch,dispatch,unit --out "$out/device.json" --results "$out/raw"
# W4's long reduction dimension can overflow the standard trace.
python -c '
from functools import partial
from calibrate.jqcalibrate import main, production
production.build = partial(production.build, options={"capabilities.trace_records":32768})
main()
' --groups prologue --out "$out/device.json" --results "$out/raw"
