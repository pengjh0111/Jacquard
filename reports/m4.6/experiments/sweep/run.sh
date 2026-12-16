#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=bench
args=(--out "$JQ_RESULTS/sweep" --schedules "$JQ_WINNERS")
python -m schedules.sweep "${args[@]}" "$@"
python -m schedules.sweep "${args[@]}" --replay "$@"
