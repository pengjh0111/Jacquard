#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

case "$#:${1-}" in
  0:) [[ ! -f third_party/install/llvm/lib/cmake/mlir/MLIRConfig.cmake ]] || exit 0 ;;
  1:--force) ;;
  *) printf 'Usage: %s [--force]\n' "$0" >&2; exit 2 ;;
esac

cmake -G Ninja -S third_party/llvm-project/llvm -B third_party/build/llvm \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_PROJECTS=mlir \
  -DLLVM_TARGETS_TO_BUILD=host \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_INSTALL_UTILS=ON \
  -DMLIR_ENABLE_BINDINGS_PYTHON=OFF \
  -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
  -DCMAKE_INSTALL_PREFIX="$PWD/third_party/install/llvm"
cmake --build third_party/build/llvm --target install
