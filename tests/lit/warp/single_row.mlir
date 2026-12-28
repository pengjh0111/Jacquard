// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-capabilities >%t
// RUN: jq-opt %t --jq-tile-to-warp="probe-single-row=3" >%t.warp
// RUN: jq-opt %t.warp --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.dot" -o /dev/null
// RUN: jq-opt %t --jq-tile-to-warp --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.base" -o /dev/null
// RUN: cmp %t.base/runtime.bin %t.dot/runtime.bin
// RUN: cmp %t.base/schedule.json %t.dot/schedule.json
// RUN: FileCheck %s --input-file=%t.dot/kernel.cu
// CHECK: singleRowPhases=3;
// RUN: not jq-opt %t --jq-tile-to-warp="probe-single-row=4" 2>&1 | FileCheck %s --check-prefix=MASK
// MASK: probe-single-row=4 exceeds the two projection bits
// RUN: sed 's/single_row_impl = @warp_dot, //' %t.warp | not jq-opt --jq-warp-workers --jq-warp-to-sched 2>&1 | FileCheck %s --check-prefix=BIND
// RUN: sed 's/single_row_impl = @warp_dot/single_row_impl = @mma_step/' %t.warp | not jq-opt --jq-warp-workers --jq-warp-to-sched 2>&1 | FileCheck %s --check-prefix=BIND
// BIND: warp.single_row_impl: missing, conflicting or duplicate binding
// RUN: sed 's/single_row_impl = @warp_dot/single_row_impl = @worker/' %t.warp | not jq-opt 2>&1 | FileCheck %s --check-prefix=HANDOFF
// HANDOFF: registry participant_warps or handoff mismatch
// RUN: sed 's/warp.single_row/removed.single_row/g' %t | not jq-opt --jq-tile-to-warp="probe-single-row=1" 2>&1 | FileCheck %s --check-prefix=MISSING
// MISSING: no registered op for warp.single_row
