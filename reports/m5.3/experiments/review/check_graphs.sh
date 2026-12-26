#!/usr/bin/env bash
set -euo pipefail
unset JQ_VLLM VLLM_PLUGINS
driver=$(cd "$(dirname "$0")" && pwd)
export OMP_NUM_THREADS=2
for task in "$@"; do
    case "$task" in
        base|cuts-base) interpreter=$ORIGINAL_PYTHON; tree=$ORIGINAL_TREE; export JQ_DIAG=$PREVIOUS ;;
        sglang) interpreter=$SGLANG_PYTHON; tree=$FINAL_TREE ;;
        vllm) interpreter=$VLLM_PYTHON; tree=$FINAL_TREE ;;
        final|cuts-final) interpreter=$FINAL_PYTHON; tree=$FINAL_TREE; export JQ_DIAG=$FINAL_CAPTURE ;;
        *) exit 2 ;;
    esac
    cd "$tree"
    export PYTHONPATH="$PWD/bench:$PWD/tests"
    timeout 2400 "$interpreter" -u "$driver/graphs.py" "$task" > "$OUT/$task.jsonl"
done
