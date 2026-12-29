#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "${JQ_NATIVE_ROOT:-$here/../../../..}"
: "${CUDA_VISIBLE_DEVICES:?one idle device}" "${OUT:?fresh absolute directory}"
[[ "$OUT" == /* && ! -e "$OUT" && "$(realpath -m "$OUT")" != "$PWD/"* ]]
PYTHONPATH=bench python -c 'from jqbench.env import require_idle; require_idle(0)'
mkdir -p "$OUT/overlay/jq/l1"
git rev-parse HEAD > "$OUT/revision"
scripts/env_report.sh > "$OUT/env.txt"
compute-sanitizer --version > "$OUT/tool.txt"
sha256sum "$here/barrier.cu" > "$OUT/source.sha256"
# Instrument an external include tree. Never modify the checked-out library.
python - "$OUT" <<'PY'
import sys
from pathlib import Path

src = Path("lib/jq/l1/page_pool.cuh").read_text()
parallel = "unsigned i = threadIdx.x; i < Units; i += blockDim.x"
serial = "unsigned i = 0; threadIdx.x == 0 && i < Units; ++i"
if src.count(parallel) != 1:
    raise SystemExit("unmatched PagePool initialization")
Path(sys.argv[1], "overlay/jq/l1/page_pool.cuh").write_text(src.replace(parallel, serial))
PY
diff -u lib/jq/l1/page_pool.cuh "$OUT/overlay/jq/l1/page_pool.cuh" >"$OUT/diagnostic.diff" || test $? = 1
fail=0
probe() {
  local name=$1 status=0
  shift
  timeout 240 "$@" > "$OUT/$name.log" 2>&1 || status=$?
  printf '%s %s\n' "$name" "$status" | tee -a "$OUT/status"
  if ((status)); then fail=1; fi
}
flags=(-std=c++20 -Ilib -Ithird_party/cutlass/include -O3 -DNDEBUG
       '--generate-code=arch=compute_90a,code=[sm_90a]' --expt-relaxed-constexpr -lineinfo)
for kernel in test_combine_unit test_dispatch test_expert; do
  for mode in memcheck synccheck initcheck racecheck; do
    probe "$kernel-$mode" compute-sanitizer --tool "$mode" --error-exitcode 1 "build/tests/lib/$kernel"
  done
done
for kernel in test_gather_rows test_tma_rows test_page_pool test_fragment; do
  probe "$kernel-synccheck" compute-sanitizer --tool synccheck --error-exitcode 1 "build/tests/lib/$kernel"
done
nvcc "${flags[@]}" "$here/barrier.cu" -o "$OUT/minimal"
for i in 0 1 2 3 4; do
  probe "plain-$i" "$OUT/minimal" "$i"
  probe "barrier-$i" compute-sanitizer --tool synccheck --num-cuda-barriers 2 --error-exitcode 1 "$OUT/minimal" "$i"
done
for kernel in test_page_pool test_fragment test_expert; do
  for config in native serial; do
    include=()
    if [[ "$config" == serial ]]; then include=(-I"$OUT/overlay"); fi
    file="$OUT/$config-$kernel"
    nvcc "${include[@]}" "${flags[@]}" "tests/lib/$kernel.cu" -o "$file" -lcuda > "$file.build" 2>&1
    probe "$config-$kernel" compute-sanitizer --tool synccheck --num-cuda-barriers 128 --error-exitcode 1 "$file"
  done
done
nvcc "${flags[@]}" tests/lib/test_dispatch.cu -o "$OUT/native-test_dispatch" -lcuda
for kernel in native-test_dispatch native-test_expert serial-test_expert; do
  probe "$kernel-racecheck" compute-sanitizer --tool racecheck --racecheck-report analysis --error-exitcode 1 "$OUT/$kernel"
done
sha256sum "$here/queue.cu" > "$OUT/queue.sha256"
nvcc "${flags[@]}" "$here/queue.cu" -o "$OUT/queue"
for i in 0 1; do
  probe "queue-$i" "$OUT/queue" "$i"
  probe "queue-$i-racecheck" compute-sanitizer --tool racecheck --racecheck-report analysis --error-exitcode 1 "$OUT/queue" "$i"
done
exit "$fail"
