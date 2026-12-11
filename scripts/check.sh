#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
scripts/build.sh
lit -sv build/tests/lit
ctest --test-dir build/tests/lib --output-on-failure
pytest -q tests/python tests/e2e
ruff check python tests
ruff format --check python tests
find compiler lib runtime tests/lib -type f \( -name '*.h' -o -name '*.hpp' -o -name '*.cpp' \
  -o -name '*.cuh' -o -name '*.cu' \) -print0 | xargs -0 -r clang-format --dry-run --Werror
