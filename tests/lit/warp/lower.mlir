// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp | jq-opt | FileCheck %s
// RUN: jq-opt %inputs/external.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp | FileCheck %s --check-prefix=EXT
// RUN: jq-opt %inputs/synthetic.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp | FileCheck %s --check-prefix=SYN
// RUN: jq-opt %inputs/small_f16.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp | FileCheck %s --check-prefix=HALF
// RUN: sed 's/per_wg: 1/per_wg: 2/' %jq_policy > %t
// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%t ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp | FileCheck %s --check-prefix=TWO
// CHECK: placement = [#jq_tile<select_place replicated>
// CHECK: jq_warp.config @cfg1
// CHECK-SAME: gemv = true
// CHECK-SAME: replica = true
// CHECK: jq_warp.role @control control warps(0, 1) regs(128)
// CHECK: jq_warp.role @weight weight warps(1, 2) regs(128)
// CHECK: jq_warp.role @act act warps(2, 3) regs(128)
// CHECK: jq_warp.role @aux aux warps(3, 4) regs(128)
// CHECK: jq_warp.role @compute compute warps(4, 12) regs(184)
// CHECK: jq_warp.opcode @dot {{.*}} router scope wg impl @router_rows
// CHECK: jq_warp.line @down_line contract @down rows 64 pages 3 page_k 256
// CHECK: jq_warp.config @cfg256
// CHECK-SAME: gemv = false
// CHECK-SAME: replica = false
// CHECK: jq_warp.ring @weight0 weight group 0 slots 9 bytes 8192 consumers 1
// CHECK: jq_warp.ring @act0 act group 0 slots 2 bytes 32768 consumers 2
// CHECK: jq_warp.ring @weight1 weight group 1 slots 9 bytes 8192 consumers 1
// CHECK: jq_warp.opcode @step {{.*}} step scope wg impl @mma_step
// CHECK: jq_warp.line @router_line contract @router
// CHECK: jq_warp.static_program @router commands [@load, @gather, @step, @logits]
// CHECK: jq_warp.opcode @choose {{.*}} @compute select scope gpu impl @topk_select
// EXT: jq_warp.static_program @shared_up
// EXT: jq_warp.static_program @shared_down
// SYN: jq_warp.config @cfg300
// SYN: contract @down rows 64 pages 5 page_k 64
// HALF: contract @down rows 64 pages 7 page_k 64
// TWO: jq_warp.config @cfg256
// TWO-SAME: states = 2 : i64, temporal = false
// TWO-SAME: width = 128
