#!/usr/bin/env bash
# From the original clean revision, using the interpreter installed from the isolated patched tree.
set -euo pipefail
driver=$(cd "$(dirname "$0")" && pwd)
export JQ_TILES_ONLY=pairwide
bash "$driver/../sweep/run.sh"
