// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp --jq-warp-roles 2>&1 | FileCheck %s
// RUN: jq-opt %inputs/synthetic.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp --jq-warp-roles | jq-opt | FileCheck %s --check-prefix=WIDE
// RUN: jq-opt %inputs/small_f16.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp --jq-warp-roles | FileCheck %s --check-prefix=HALF
// RUN: jq-opt %inputs/external.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp --jq-warp-roles | FileCheck %s --check-prefix=EXT
// CHECK: jq_warp.config @cfg1
// CHECK: @control control warps(0, 1) regs(128) {interpreter = [@plan]}
// CHECK: @compute compute warps(4, 12) regs(184) {interpreter = [@step, @wait, @end, @reduce, @merge, @global, @dot, @swiglu, @weighted_slot, @choose]}
// CHECK: jq_warp.config @cfg256
// CHECK: @compute compute warps(4, 12) regs(184) {interpreter = [@step, @wait, @end, @reduce, @merge, @global, @logits, @swiglu, @weighted_slot, @choose]}
// CHECK: jq_warp.opcode @step {{.*}}variants = array<i64: 8, 16, 32, 64, 128, 256>
// WIDE: jq_warp.config @cfg300
// WIDE: jq_warp.opcode @step {{.*}}variants = array<i64: 8, 16, 32, 64, 128, 256>
// HALF: jq_warp.config @cfg64
// HALF: jq_warp.opcode @step {{.*}}variants = array<i64: 8, 16, 32, 64>
// EXT: @aux aux warps(3, 4) regs(128) {interpreter = []}
// EXT: @compute compute warps(4, 12) regs(184) {interpreter = [@step, @wait, @end, @reduce, @merge, @global, @swiglu, @store_f32, @weighted_slot]}
