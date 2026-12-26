#!/usr/bin/env bash
# Run from the report checkout. Use absolute scratch and worktree paths.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export E="${here%/*}"
cd "$here/../../../.."
task=${1:-verify}
if [[ $task == verify ]]; then
    exec python "$here/verify.py" "${2:-$E/../results/review}"
fi
: "${LAB:?native worktrees and environments}" "${OUT:?absolute scratch directory}"
[[ $LAB == /* && $OUT == /* ]]
export ORIGINAL_TREE=${ORIGINAL_TREE:-$LAB/base} FINAL_TREE=${FINAL_TREE:-$LAB/final}
export PREVIOUS=${PREVIOUS:-$LAB/capture-base} FINAL_CAPTURE=${FINAL_CAPTURE:-$LAB/capture-final}
export ORIGINAL_PYTHON=${ORIGINAL_PYTHON:-$LAB/env-base/bin/python}
export FINAL_PYTHON=${FINAL_PYTHON:-$LAB/env-final/bin/python}
export JQ_CACHE=${JQ_CACHE:-$LAB/inputs} TAIL_CACHE=${TAIL_CACHE:-$LAB/tail-data}
export JQ_DIAG=$FINAL_CAPTURE OMP_NUM_THREADS=2
unset VLLM_PLUGINS JQ_VLLM JQ_LAYOUT
mkdir -p "$OUT"
cd "$FINAL_TREE"
export PATH="${FINAL_PYTHON%/*}:$PATH" PYTHONPATH="$PWD/bench:$PWD/tests"
case "$task" in
    contracts)
        "$FINAL_PYTHON" "$here/contracts.py" > "$OUT/contracts.json"
        ;;
    inputs)
        "$FINAL_PYTHON" "$here/inputs.py" | gzip -n > "$OUT/inputs.json.gz"
        ;;
    graphs)
        : "${CUDA_VISIBLE_DEVICES:?one idle GPU}" "${SGLANG_PYTHON:?}" "${VLLM_PYTHON:?}"
        tags=(base sglang vllm final cuts-base cuts-final)
        bash "$here/check_graphs.sh" "${tags[@]}"
        for tag in "${tags[@]}"; do
            name=graph-$tag
            if [[ $tag == cuts-* ]]; then name=$tag; fi
            grep '^{' "$OUT/$tag.jsonl" | gzip -n > "$OUT/$name.jsonl.gz"
        done
        ;;
    retest|shared|update)
        : "${CUDA_VISIBLE_DEVICES:?one idle GPU}"
        if [[ $task == shared ]]; then
            export PYTHONPATH="$PWD/reports/m5.2/experiments/core:$PWD/reports/m5.1/diagnosis:$PYTHONPATH:$PWD/reports/m5.1/experiments/E2"
        elif [[ $task == retest ]]; then
            : "${SGLANG_PYTHON:?}"
        fi
        timeout 3600 "$FINAL_PYTHON" -u "$here/$task.py" | gzip -n > "$OUT/$task.jsonl.gz"
        ;;
    *)
        echo "review task '$task' must be verify, contracts, inputs, graphs, retest, update or shared" >&2
        exit 2
        ;;
esac
