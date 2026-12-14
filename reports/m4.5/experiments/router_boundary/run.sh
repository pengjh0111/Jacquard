#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH="bench:tests:tests/e2e:${PYTHONPATH:-}" python "$(dirname "$0")/measure.py" --out "${JQ_RESULTS:-reports/m4.5/results}/router_boundary.json"
