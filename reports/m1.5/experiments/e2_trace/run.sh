#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=bench python -m jqbench.latency --spec specs/qwen3_30b_a3b.json \
    --routing natural --buckets 1,64,256 --trace --out reports/m1.5/results/e2_trace.json
