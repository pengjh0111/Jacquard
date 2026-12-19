#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
PYTHONPATH=bench python -m probe.reconf --out "${JQ_RESULTS:?Set an out-of-tree results directory}/E3" "$@"
