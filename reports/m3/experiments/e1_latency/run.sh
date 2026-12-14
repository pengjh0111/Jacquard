#!/usr/bin/env bash
set -euo pipefail
# For the baseline, invoke this script from a separate 422210a checkout
# with its own installed package, passing m15 as the argument.
version=${1:-m3}
out=${JQ_RESULTS:-reports/m3/results}
mkdir -p "$out"
export PYTHONPATH=bench${PYTHONPATH:+:$PYTHONPATH}
args=(--spec specs/qwen3_30b_a3b.json --device "${JQ_BENCH_DEVICE:-0}")
python -m jqbench.latency "${args[@]}" --mode internal --routing natural \
    --out "$out/${version}_internal.json"
python -m jqbench.latency "${args[@]}" --mode external --routing uniform \
    --routing zipf:1.2 --routing hot:8 --out "$out/${version}_external.json"
if [[ $version == m3 ]]; then
    python reports/m3/experiments/e1_latency/bucket_profile.py "${args[@]}" --out "$out/e1_profile.json"
fi
