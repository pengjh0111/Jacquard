// RUN: jq-compile --calibration %cost_cc90_4sm %inputs/internal.mlir --target %jq_targets/sm90a.yaml --device %inputs/device_cc90_4sm.json --policy %jq_policy --ops %jq_ops --out-dir %t.a --dump-ir
// RUN: jq-compile --calibration %cost_cc90_4sm %inputs/internal.mlir --target %jq_targets/sm90a.yaml --device %inputs/device_cc90_4sm.json --policy %jq_policy --ops %jq_ops --out-dir %t.b --dump-ir
// RUN: diff -r %t.a %t.b
// RUN: FileCheck %s --input-file=%t.a/kernel.cu

// CHECK: constexpr int Threads = 384, Grid = 4;
// CHECK: enum Kind : uint16_t {
// CHECK-NEXT: router_n8 = 0,
// CHECK: l1::WgRing<weightsStages> weights(
// CHECK: l1::WgRing<activationsStages> activations(
// CHECK: __device__ const TaskDesc kStaticTasks[] = {
// CHECK-NEXT: {0, 0, 4294967295u, 0, {{[0-9]+}}u, {0, 0, 0, 1, 0, 4}},
// CHECK: __device__ const int kStaticIndex[9][3][Grid][2]
// CHECK: __device__ const uint32_t kOwner_w13[]
// CHECK: case w2_n256: load_weights_w2<256>(c, d); break;
// CHECK: case w2_n256: load_activations_w2<256>(c, d); break;
// CHECK: case w2_n256: compute_w2<256>(c, d); break;
// CHECK: extern "C" __global__ void __launch_bounds__(jqk::Threads, 1) jq_moe_layer(const __grid_constant__ jq::KernelParams p)
// CHECK: l0::regs_dec<40>();
// CHECK: l0::regs_inc<232>();
