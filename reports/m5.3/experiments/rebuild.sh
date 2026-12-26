#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
python "$d/accept.py"
python "$d/summarize.py"
python "$d/release/reduce_release.py" "$d/../results"
