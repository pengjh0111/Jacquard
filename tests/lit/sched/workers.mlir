// RUN: jq-opt %inputs/external.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-capabilities --jq-tile-to-warp --jq-warp-workers --jq-warp-to-sched >%t
// RUN: jq-opt %t | FileCheck %s
// RUN: sed 's/@op0 code 0/@op0 code 7/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=CODE
// CHECK: warp.config @workers
// CHECK: warp.worktype {{.*}} chain warpgroup
// CHECK: warp.worktype {{.*}} feed warp
// CHECK: warp.pool
// CHECK: warp.mode
// CHECK: warp.lease_line @static_w13
// CHECK: warp.static_lease
// CHECK: warp.lease_line @routed_w2
// CHECK: warp.controller count 1
// CHECK: warp.opcode @op0 code 0 worktype
// CHECK: execplan.kernel @jq_moe
// CHECK-SAME: interval = array<i64: 1, 128>
// CHECK: execplan.events
// CHECK: execplan.workspace
// CHECK-SAME: leases =
// CHECK: execplan.smem
// CODE: invalid work type or index
