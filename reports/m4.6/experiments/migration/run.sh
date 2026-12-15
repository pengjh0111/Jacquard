#!/usr/bin/env bash
set -euo pipefail
# Run from each clean revision with its own installed package.
PYTHONPATH="bench:${PYTHONPATH:-}" python "$(dirname "$0")/compare.py" "$@"
