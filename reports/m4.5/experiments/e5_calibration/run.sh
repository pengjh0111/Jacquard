#!/usr/bin/env bash
set -euo pipefail
# Use the checkout named by the respective stamp and its built probes.
PYTHONPATH="bench:bench/calibrate:${PYTHONPATH:-}" python -m jqcalibrate \
  --device "${JQ_BENCH_DEVICE:-0}" --groups "${1:?step or dispatch}" \
  --out "${JQ_CALIBRATION:?output calibration path}" --results "${JQ_RESULTS:-reports/m4.5/results}"
