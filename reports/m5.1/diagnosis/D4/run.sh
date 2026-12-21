#!/usr/bin/env bash
set -euo pipefail
dir=$(cd -- "$(dirname -- "$0")" && pwd)
export JQ_CSV=${JQ_CSV:-$(dirname -- "$dir")}
if [[ -f "$dir/replay/model.py" ]]; then
  python "$dir/replay/model.py"
fi
python "$dir/../analyze.py" "${dir##*/}"
printf 'Expanded event tables, where applicable, are in %s/%s\n' "$JQ_CSV" "${dir##*/}"
