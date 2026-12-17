#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=bench
mkdir -p "$JQ_RESULTS"
case "${1:-measure}" in
  audit)
    python "$(dirname "$0")/registers.py" "$JQ_RESULTS/registers.json"
    ;;
  tune)
    for backend in vllm sglang
    do
      "/workspace/llm-stack/envs/$backend/bin/python" -m compare.tune "$backend" --out "$JQ_RESULTS/configs"
    done
    ;;
  profile)
    python "$(dirname "$0")/profile_cases.py" --cache "$JQ_CACHE" --out "$JQ_RESULTS/compare" "${@:2}"
    ;;
  measure)
    python -m compare.run --cache "$JQ_CACHE" --out "$JQ_RESULTS/compare" \
      --m15 "$JQ_M15" --m4 "$JQ_M4" "${@:2}"
    ;;
  *) exit 2 ;;
esac
