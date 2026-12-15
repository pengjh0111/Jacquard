// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-events --jq-tile-decompose --jq-tile-to-warp --jq-warp-roles 2>&1 | FileCheck %s
// RUN: jq-opt %inputs/synthetic.mlir %program --jq-tile-events --jq-tile-decompose --jq-tile-to-warp --jq-warp-roles | jq-opt | FileCheck %s --check-prefix=WIDE
// RUN: jq-opt %inputs/small_f16.mlir %program --jq-tile-events --jq-tile-decompose --jq-tile-to-warp --jq-warp-roles | FileCheck %s --check-prefix=HALF
// RUN: jq-opt %inputs/external.mlir %program --jq-tile-events --jq-tile-decompose --jq-tile-to-warp --jq-warp-roles | FileCheck %s --check-prefix=EXT
// CHECK: @cfg256 dropped intermediate widths array<i64: 32, 64>
// CHECK: jq_warp.config @cfg1
// CHECK: @control control warps(0, 1) regs(40) {interpreter = [@plan]}
// CHECK: @compute compute warps(4, 12) regs(232) {interpreter = [@step, @wait, @end, @reduce, @dot, @swiglu, @weighted_slot, @choose]}
// CHECK: jq_warp.config @cfg256
// CHECK-SAME: estimated_bytes = 262144
// CHECK: @compute compute warps(4, 12) regs(232) {interpreter = [@step, @wait, @end, @reduce, @logits, @swiglu, @weighted_slot, @choose]}
// CHECK: jq_warp.opcode @step {{.*}}variants = array<i64: 8, 16, 128, 256>
// WIDE: jq_warp.config @cfg300
// WIDE: jq_warp.opcode @step {{.*}}variants = array<i64: 8, 16, 128, 256>
// HALF: jq_warp.config @cfg64
// HALF: jq_warp.opcode @step {{.*}}variants = array<i64: 8, 16, 32, 64>
// EXT: @aux aux warps(3, 4) regs(40) {interpreter = []}
// EXT: @compute compute warps(4, 12) regs(232) {interpreter = [@step, @wait, @end, @reduce, @swiglu, @store_f32, @weighted_slot]}
