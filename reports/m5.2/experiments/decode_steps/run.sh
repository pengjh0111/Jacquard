#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?completed vLLM smoke}"
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "$(cat "$OUT/commit")"
python "$(dirname "$0")/extract.py"
