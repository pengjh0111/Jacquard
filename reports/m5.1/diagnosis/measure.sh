#!/usr/bin/env bash
# Full H800 acquisition. Use an independent report checkout for new results.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "${JQ_BASE:?Set JQ_BASE to the clean reference worktree installed in this Python environment}"
test "$(git rev-parse HEAD)" = "$(git rev-parse 835eef4)"
test -z "$(git status --porcelain)"
: "${JQ_DIAG:?Use a new absolute path outside git for scratch data}"
: "${JQ_CACHE:?Set JQ_CACHE to a directory for seed 919 input data}"
export OMP_NUM_THREADS=2
export PYTHONPATH="$here:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$JQ_DIAG/data"
export CUDA_VISIBLE_DEVICES=1
scripts/env_report.sh > "$here/env.txt"
for patch in "$here"/patches/*.patch; do git apply --check "$patch"; done
all=W1,W2,W3,W4,W5
core=W1,W5
routes=internal,external
forms=gemv1,gemv2,gemv4,gemv8,gemv16,mma1,mma2,mma4,mma8,mma16
build_set() { python "$here/build.py" "$@"; }
assemble_set() { python "$here/instrument.py" "$@"; }
build_set "$all" "$routes" L0 prod,trace
build_set "$all" "$routes" L2 prod,trace
build_set "$core" "$routes" L4,L5 prod,trace
build_set "$core" external L0_3,L0_4 prod,trace
build_set W1,W2,W5 internal "$forms" prod
build_set W1,W2,W4 "$routes" pair prod,trace
# Preserve the original chooser rejection before using P2.
build_set W1 internal L6 prod
build_set W4 external pair64,pair32 prod
build_set W1 internal pair16 prod
compiler="$JQ_DIAG/experimental"
if [[ ! -d "$compiler" ]]; then
  git worktree add --detach "$compiler" 835eef4
  mkdir -p "$compiler/third_party/install" "$compiler/third_party/cutlass"
  ln -s "$repo/third_party/install/llvm" "$compiler/third_party/install/llvm"
  ln -s "$repo/third_party/cutlass/include" "$compiler/third_party/cutlass/include"
  git -C "$compiler" apply "$here"/patches/P{2,6}-*.patch
fi
if [[ ! -f "$JQ_DIAG/package/jacquard/bin/jq-compile" ]]; then
  python -m pip install --target "$JQ_DIAG/package" --no-build-isolation --no-deps "$compiler"
fi
(
  export PYTHONPATH="$JQ_DIAG/package:$PYTHONPATH"
  build_set W5 internal L6-full prod
  build_set "$core" "$routes" L6 prod,trace
  build_set "$core" external L6_3,L6_4 prod,trace
  build_set W1,W2,W4 "$routes" pairwide prod,trace
)
assemble_set "$all" "$routes" L0,L2 time
assemble_set "$core" "$routes" L0 compare,P3,P3trace
assemble_set "$core" "$routes" L2 directtime
assemble_set "$core" "$routes" L0,L2,L6 P1,P1time,P1trace
assemble_set "$core" "$routes" L4,L6 time
assemble_set "$core" external L0_3,L0_4,L6_3,L6_4 time
assemble_set W1 "$routes" L0 repeat,P5,P5time
assemble_set W1,W3 "$routes" L0 P4d3,P4d4
assemble_set W1,W2,W5 internal "$forms" time
cmake --build "$repo/build" --target p13_workers
p13="$repo/build/bench/probe/p13_workers"
python "$here/static.py" "$p13" | tee "$here/D5/sass.txt"
python "$here/resources.py"
for probe in p16_sources p17_intervals p18_frontend; do
  flags=()
  if [[ $probe == p17_intervals ]]; then flags=(-DJQ_KERNEL_TIMING); fi
  nvcc -arch=sm_90a -O3 -lineinfo -std=c++20 --expt-relaxed-constexpr "${flags[@]}" \
    -I"$repo/lib" -I"$repo/third_party/cutlass/include" "$repo/bench/probe/$probe.cu" \
    -lcuda -o "$JQ_DIAG/$probe"
done
python "$here/collect.py" D2 "$core"
python "$here/boundaries.py" D2
export CUDA_VISIBLE_DEVICES=0
python "$here/capture.py" D3 "$core"
python "$here/collect.py" D3 "$core"
python "$here/collect.py" D7 W1,W3
python "$here/collect.py" D9 W1,W2,W5
python "$here/collect.py" D11 W1,W2,W4
python "$here/probe.py" p17_intervals 2048 8 combine
python "$here/probe.py" p16_sources sources
python "$here/probe.py" p16_sources reuse
export CUDA_VISIBLE_DEVICES=2
python "$here/capture.py" timeline W1,W5,W4,W2,W3
python "$here/capture.py" mixed W1,W5
python "$here/collect.py" D5 W1
python "$here/collect.py" D6,D10 "$core"
python "$here/boundaries.py" D10
python "$here/probe.py" p17_intervals bootstrap
python "$here/probe.py" p17_intervals 2048 8 pack
python "$here/probe.py" p18_frontend operations
python "$here/D1/words.py"
python "$here/D5/straight.py"
cp "$JQ_DIAG/linear.txt" "$here/D5/"
for w in 4 16 64 128 256; do
  "$p13" kind=control w="$w" reps=50 > "$JQ_DIAG/data/control$w.jsonl"
done
python "$here/events.py"
python "$here/D6/replay/model.py" --capture
python "$here/archive.py"
bash "$here/run.sh"
