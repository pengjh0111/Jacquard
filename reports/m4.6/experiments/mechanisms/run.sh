#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=bench python "$(dirname "$0")/measure.py" --out "$JQ_RESULTS/mechanisms" "$@"
