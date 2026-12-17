#!/usr/bin/env bash
set -euo pipefail
repo=$PWD
driver="$repo/reports/m4.5/experiments/e1_latency/measure.py"
mkdir -p "$JQ_RESULTS"
for rev in 3c2223f 8f69257 ceb630a e444b7d 617ab5d 8b465bd 40745e8 43bca98 2b45938 08835cc 747b9d0 bca3fcb 20cc83a ac65c9a 36dc60a 00c4119 d857fac
do
  tree="$JQ_ROOT/tree$rev"
  pkg="$JQ_ROOT/pkg$rev"
  if [[ ! -d "$tree" ]]
  then
    git worktree add --detach "$tree" "$rev"
    mkdir -p "$tree/third_party/install"
    ln -s "$repo/third_party/install/llvm" "$tree/third_party/install/llvm"
    ln -s "$repo/third_party/cutlass/include" "$tree/third_party/cutlass/include"
  fi
  if [[ ! -s "$JQ_RESULTS/$rev.json" ]]
  then
    (cd "$tree"
      cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(command -v python)"
      cmake --build build --target jq-compile jq-opt jq-runtime jq-lib-registry
      cmake --install build --prefix "$pkg"
      cp -r python/jacquard "$pkg/"
      mkdir -p "$pkg/jacquard-0.1.0.dist-info"
      printf 'Name: jacquard\nVersion: 0.1.0\n' > "$pkg/jacquard-0.1.0.dist-info/METADATA"
      export PYTHONPATH="bench:tests:$pkg"
      "$JQ_INTERPRETER" -c 'from jacquard.driver import package_dir
import jacquard
from pathlib import Path
assert package_dir() == Path(jacquard.__file__).parent == Path(__import__("sys").argv[1]) / "jacquard"' "$pkg"
      "$JQ_INTERPRETER" "$driver" --out "$JQ_RESULTS/$rev.json"
    )
  fi
done
