#!/usr/bin/env bash
set -euo pipefail
# Keep the working tree clean between individual commands.
declare -A results
for dist in uniform zipf:0.8 zipf:1.2 hot:8; do
    for mode in latency trace; do
        flags=()
        if [[ $mode == trace ]]; then flags+=(--trace); fi
        path="reports/m1.5/results/e3_${mode}_${dist/:/_}.json"
        PYTHONPATH=bench python -m jqbench.latency --spec specs/qwen3_30b_a3b.json \
            --mode external --routing "$dist" --buckets 16,64,256 "${flags[@]}" --out "$path"
        results[$path]=$(<"$path")
        unlink "$path"
    done
done
for path in "${!results[@]}"; do
    printf '%s\n' "${results[$path]}" >"$path"
done
