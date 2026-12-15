// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp --jq-warp-roles --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.internal" -o /dev/null
// RUN: FileCheck %s --check-prefix=INT < %t.internal/kernel.cu
// RUN: jq-opt %inputs/small_f16.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp --jq-warp-roles --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.small_f16" -o /dev/null
// RUN: FileCheck %s --check-prefix=HALF < %t.small_f16/kernel.cu
// RUN: jq-opt %inputs/external.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp --jq-warp-roles --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.external" -o /dev/null
// RUN: FileCheck %s --check-prefix=EXT < %t.external/kernel.cu
// RUN: jq-opt %inputs/synthetic.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp --jq-warp-roles --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.synthetic" -o /dev/null
// RUN: FileCheck %s --check-prefix=SYN < %t.synthetic/kernel.cu
// RUN: FileCheck %s --check-prefix=MAN < %t.internal/manifest.json
// INT: using T = cutlass::bfloat16_t
// INT: namespace b1
// INT: using Dots = jq::l2::route::RouterRows<T>
// INT: Dots::run
// INT: l0::launch_dependents();
// INT: l0::prefetch_l2
// INT: l0::wait_dependency();
// INT: l0::regs_dec<128>
// INT: l0::regs_inc<184>
// INT: __launch_bounds__(384, 1) void jq_moe_b1(
// INT: namespace b256
// INT: case 32: execute<256>
// INT: __launch_bounds__(384, 1) void jq_moe_b256(
// HALF: using T = cutlass::half_t
// HALF: namespace b64
// HALF: Store<N>::run
// EXT: namespace b128
// EXT: c.combine().arrive
// EXT-NOT: ChooseOp
// SYN: namespace b300
// SYN: jq_moe_b300(
// MAN: "kernels"
// MAN: "name": "jq_moe_b1"
// MAN: "pdl": true
// MAN: "name": "jq_moe_b256"
// MAN: "markers"
// MAN: "first_w2_weight"
