#!/usr/bin/env bash
# One pass produces the common E2 through E6 measurements.
set -euo pipefail
export PYTHONPATH=bench
python "$(dirname "$0")/measure.py" --cache "${JQ_CACHE:?Input cache}" \
    --out "${JQ_RESULTS:?Out-of-tree results directory}" "$@"
