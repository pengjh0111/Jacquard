#!/usr/bin/env bash
set -euo pipefail
script=$(realpath "$(dirname "$0")/reference.py")
out=$(realpath -m "${1:?output directory outside the reference checkout}")
mkdir -p "$out"
cd "${JQ_M5:?path to the isolated c24225e worktree}"
export PYTHONPATH="$PWD/bench"
python "$script" "$out/reference.json" >"$out/reference.md"
cat "$out/reference.md"
