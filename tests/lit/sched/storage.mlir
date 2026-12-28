// RUN: jq-opt %inputs/external.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-capabilities --jq-tile-to-warp --jq-warp-workers -o %t.in
// RUN: jq-opt %t.in --jq-warp-to-sched -o %t.plan
// RUN: jq-opt %t.plan --jq-emit-cuda="out-dir=%t.good" -o /dev/null
// RUN: jq-opt %t.in --jq-warp-to-sched=trace=true -o %t.trace
// RUN: jq-opt %t.trace --jq-emit-cuda="out-dir=%t.traced" -o /dev/null
// RUN: sed -E '/execplan.kernel /s/grid\([0-9]+\)/grid(1)/' %t.plan | not jq-opt 2>&1 | FileCheck %s --check-prefix=GRID
// GRID: launch disagrees with schedule: grid 1
// RUN: sed '/execplan.kernel /s/interval = array<i64: 1,/interval = array<i64: 2,/' %t.plan | not jq-opt 2>&1 | FileCheck %s --check-prefix=INTERVAL
// INTERVAL: interval disagrees with schedule
// RUN: sed '/execplan.kernel /s/placement(round_robin)/placement(lpt)/' %t.plan | not jq-opt 2>&1 | FileCheck %s --check-prefix=PLACEMENT
// PLACEMENT: unsupported static placement lpt
// RUN: sed -E '/execplan.kernel /s/nvcc_arch = "[^"]+"/nvcc_arch = "bad_arch"/' %t.plan | not jq-opt 2>&1 | FileCheck %s --check-prefix=TARGET
// TARGET: target disagrees with jq.target:
// TARGET-SAME: bad_arch
// RUN: sed -E '/execplan.events /s/( h = array<i64: [0-9]+, )[0-9]+>/\11>/' %t.plan | not jq-opt 2>&1 | FileCheck %s --check-prefix=READY
// READY: inconsistent region "h"
// RUN: sed -E '/execplan.events /s/pack_done = array<i64: [0-9]+, [0-9]+>, //' %t.plan | not jq-opt 2>&1 | FileCheck %s --check-prefix=PACK
// PACK: missing region "pack_done"
// RUN: sed -E '/execplan.workspace /s/(pairs = array<i64: [0-9]+, )[0-9]+>/\14>/' %t.plan | not jq-opt 2>&1 | FileCheck %s --check-prefix=PAIRS
// PAIRS: inconsistent region "pairs"
// RUN: sed -E '/execplan.workspace /s/leases = array<i64: [0-9]+, [0-9]+>, //' %t.plan | not jq-opt 2>&1 | FileCheck %s --check-prefix=LEASE
// LEASE: missing region "leases"
// RUN: sed -E '/execplan.smem /s/(pages = array<i64: [0-9]+, )[0-9]+>/\1128>/' %t.plan | not jq-opt 2>&1 | FileCheck %s --check-prefix=PAGES
// PAGES: inconsistent region "pages"
// RUN: sed '/execplan.kernel /s/trace = false/trace = true/' %t.plan | not jq-opt 2>&1 | FileCheck %s --check-prefix=TRACE
// TRACE: byte capacity
// A correct replacement of the kernel alone cannot legitimize stale lines.
// RUN: sed '/warp.lease_line @routed_w2 /d' %t.plan | not jq-opt 2>&1 | FileCheck %s --check-prefix=DOWN
// DOWN: incomplete projection lines
// RUN: sed '/warp.static_lease @static_w2 /d' %t.plan | not jq-opt 2>&1 | FileCheck %s --check-prefix=STATIC
// STATIC: missing static placement
// RUN: sed -E '/warp.static_lease /s/workers = [0-9]+/workers = 0/' %t.plan | not jq-opt 2>&1 | FileCheck %s --check-prefix=WORKERS
// WORKERS: inconsistent static placement
// RUN: sed -E '/warp.lease_line @routed_w2 /s/record_stride = [0-9]+/record_stride = 1/' %t.plan | not jq-opt 2>&1 | FileCheck %s --check-prefix=STRIDE
// STRIDE: invalid grouped record stride
// RUN: sed -E '/warp.lease_line @routed_w2 /s/bands = [0-9]+/bands = 99/' %t.plan | not jq-opt 2>&1 | FileCheck %s --check-prefix=BANDS
// BANDS: inconsistent routed band count
// RUN: sed 's/after \[@routed_w13\]/after [@routed_w13, @static_w13]/' %t.plan | not jq-opt 2>&1 | FileCheck %s --check-prefix=EXTRA
// EXTRA: unsupported predecessors
// RUN: sed '/warp.static_lease @static_w2 /d' %t.in | not jq-opt --jq-warp-to-sched 2>&1 | FileCheck %s --check-prefix=STATIC
