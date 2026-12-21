#!/usr/bin/env bash
set -euo pipefail
: "${JQ_DIAG:?completed core capture}"
export PYTHONPATH="$PWD/reports/m5.1/diagnosis/D6/replay"
python "$(dirname "$0")/capture.py"
