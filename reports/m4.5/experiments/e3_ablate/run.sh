#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$0")
PYTHONPATH="bench:${PYTHONPATH:-}" python -m jqbench.ablate --grid "$here/cumulative.json" --out "${JQ_RESULTS:-reports/m4.5/results}/$1.jsonl"
