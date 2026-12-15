#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$0")
for experiment in "$@"; do
  case "$experiment" in
    wp[0-9][0-9]) grid=cumulative ;;
    *) grid=$experiment ;;
  esac
  PYTHONPATH="bench:${PYTHONPATH:-}" python -m jqbench.ablate --grid "$here/$grid.json" --out "${JQ_RESULTS:-reports/m4.5/results}/$experiment.jsonl"
done
