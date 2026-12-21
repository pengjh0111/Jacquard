#!/usr/bin/env bash
# Build only inside a disposable virtual environment.
set -euo pipefail
: "${OUT:?an empty scratch tree}"
driver=$(cd "$(dirname "$0")" && pwd)
test -z "$(git status --porcelain)"
test ! -e "$OUT"
mkdir "$OUT"
git archive HEAD |tar -x -C "$OUT"
mkdir -p "$OUT"/third_party/{install,cutlass}
ln -s "$PWD/third_party/install/llvm" "$OUT/third_party/install/llvm"
ln -s "$PWD/third_party/cutlass/include" "$OUT/third_party/cutlass/include"
(cd "$OUT"; git apply "$driver/windows.patch")
