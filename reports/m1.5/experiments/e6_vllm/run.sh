#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=bench python -m jqbench.latency --spec specs/qwen3_30b_a3b.json \
    --mode external --engine vllm --routing uniform --routing zipf:1.2 --buckets 1,16,64,256 \
    --out reports/m1.5/results/e6_vllm.json
