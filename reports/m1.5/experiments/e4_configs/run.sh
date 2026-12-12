#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=bench python -m jqbench.sweep --grid reports/m1.5/experiments/e4_configs/grid.json \
    --out reports/m1.5/results/e4_configs.json
