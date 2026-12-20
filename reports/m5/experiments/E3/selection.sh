#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$JQ_RESULTS/E3"
PYTHONPATH=bench python "$(dirname "$0")/select.py" >"$JQ_RESULTS/E3/selection.json"
