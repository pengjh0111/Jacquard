#!/usr/bin/env bash
# Read the existing matched E1 and E2 records. No GPU launches.
set -euo pipefail
python "$(dirname "$0")/../results.py" "${JQ_RESULTS:?Out-of-tree results directory}"
