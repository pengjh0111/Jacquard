// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp --jq-warp-roles --jq-warp-to-sched >%t
// RUN: jq-opt %t | FileCheck %s
// RUN: sed 's/table offsets \[0,/table offsets [1,/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=INVALID
// RUN: sed 's/planning variants [0-9]*/planning variants 0/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=PLAN
// RUN: jq-opt %inputs/external.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp --jq-warp-roles --jq-warp-to-sched | FileCheck %s --check-prefix=EXT
// RUN: jq-opt %inputs/small_f16.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp --jq-warp-roles --jq-warp-to-sched | FileCheck %s --check-prefix=F16
// RUN: jq-opt %inputs/synthetic.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp --jq-warp-roles --jq-warp-to-sched | FileCheck %s --check-prefix=SYN
// CHECK: jq_sched.kernel @jq_moe_b1 config(@cfg1) grid(132) threads(384)
// CHECK-NOT: ready_selection
// CHECK: jq_sched.table offsets [0, 2, 4, 6
// CHECK: jq_sched.planning variants 1 router 128 shared 0 select [0]
// CHECK: jq_sched.kernel @jq_moe_b256
// CHECK: jq_sched.events {{.*}}ready_merge = array<i64: 130, 512>
// CHECK: jq_sched.workspace {{.*}}events = array<i64: 0, 2572>
// CHECK: jq_sched.smem {{.*}}plan_pairs = array<i64: {{[0-9]+}}, 8192>
// CHECK: jq_sched.planning variants 2147516555 router 16 shared 0 select [0, 1, 2, 3
// INVALID: invalid static command offsets
// PLAN: invalid planning variants
// EXT: jq_sched.planning variants 32907 router 0 shared 16 select []
// F16: jq_sched.planning variants 139 router 1 shared 0 select [0, 1, 2, 3]
// SYN: jq_sched.planning variants 2147516555 router 16 shared 0 select [0, 1, 2, 3
// RUN: sed 's/config(@cfg1)/config(@missing)/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=CONFIG
// RUN: sed 's/weight_slots = array<i64: 0, [0-9]*/weight_slots = array<i64: -1, 99/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=RANGE
// RUN: sed 's/events = array<i64: 0, [0-9]*/events = array<i64: 0, 5/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=BYTES
// RUN: sed 's/cta_done = array<i64: [0-9]*/cta_done = array<i64: 0/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=ALIAS
// CONFIG: invalid launch configuration
// RANGE: invalid region "weight_slots"
// BYTES: expected whole counter region
// ALIAS: overlapping regions at 0
// RUN: sed 's/cluster: {size: 2}/cluster: {size: 4}/' %jq_policy >%t.cs
// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%t.cs ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp --jq-warp-roles --jq-warp-to-sched | FileCheck %s --check-prefix=SHORT
// RUN: sed 's/cluster: {size: 2}/cluster: {size: 3}/' %jq_policy >%t.cs
// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%t.cs ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp 2>&1 | FileCheck %s --check-prefix=ABSENT
// SHORT: jq_sched.kernel @jq_moe_b1 config(@cfg1) grid(120)
// ABSENT: cluster.size=3 unavailable, unverified or nonresident
