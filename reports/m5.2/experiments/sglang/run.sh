#!/usr/bin/env bash
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
entry=$(mktemp -d)
trap 'rm -rf "$entry"' EXIT
mkdir "$entry/jq_sglang_probe-0.dist-info"
printf 'Name: jq-sglang-probe\nVersion: 0\n' >"$entry/jq_sglang_probe-0.dist-info/METADATA"
printf '[sglang.srt.plugins]\njacquard = jq_sglang_probe:register\n' >"$entry/jq_sglang_probe-0.dist-info/entry_points.txt"
export SGLANG_PLUGINS=jacquard SGLANG_REQUIRED_PLUGINS=jacquard
PYTHONPATH="$entry:$dir:${PYTHONPATH:-}" python "$dir/probe.py" --moe-runner-backend jacquard
