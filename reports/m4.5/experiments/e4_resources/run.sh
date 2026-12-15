#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH="bench:${PYTHONPATH:-}" python "$(dirname "$0")/measure.py" --out "${JQ_RESULTS:-reports/m4.5/results}/${1:-resources}.json" "${@:2}"
