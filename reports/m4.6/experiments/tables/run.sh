#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$0")
out=${JQ_RESULTS:-reports/m4.6/results}
python "$here/mechanisms.py" "$out/mechanisms" > "$out/mechanisms.md"
python "$here/paired.py" "$out/mechanisms" >> "$out/mechanisms.md"
python "$here/search.py" "$out/sweep" "${JQ_WINNERS:-bench/schedules}" > "$out/search.md"
python "$here/calibration.py" <(git show "ac65c9a:$1") "$1" "$out" > "$out/calibration.md"
