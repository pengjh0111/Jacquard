#!/bin/bash
# Reuse shared E2 observations, E1 timings and the checked-in WP10 calibration.
set -euo pipefail
python "$(dirname "$0")/../results.py" "${JQ_RESULTS:?E1, E2 and E6 results directory}"
