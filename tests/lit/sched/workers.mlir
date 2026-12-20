// RUN: jq-opt %inputs/external.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-capabilities --jq-tile-to-warp --jq-warp-workers --jq-warp-to-sched >%t
// RUN: jq-opt %t | FileCheck %s
// RUN: sed 's/@op0 code 0/@op0 code 7/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=CODE
// CHECK: jq_warp.config @workers
// CHECK: jq_warp.worktype {{.*}} permute warp
// CHECK: jq_warp.worktype {{.*}} chain warpgroup
// CHECK: jq_warp.pool
// CHECK: jq_warp.mode
// CHECK: jq_warp.lease_line @static_w13
// CHECK: jq_warp.static_lease
// CHECK: jq_warp.lease_line @routed_w2
// CHECK: jq_warp.controller count 1
// CHECK: jq_warp.opcode @op0 code 0 worktype
// CHECK: jq_sched.kernel @jq_moe
// CHECK-SAME: interval = array<i64: 1, 128>
// CHECK: jq_sched.events
// CHECK: jq_sched.workspace
// CHECK-SAME: leases =
// CHECK: jq_sched.smem
// CODE: invalid work type or index
