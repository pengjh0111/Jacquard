// RUN: jq-compile --calibration %cost_cc90_4sm %inputs/internal.mlir --target %jq_targets/sm90a.yaml --device %inputs/device_cc90_4sm.json --policy %jq_policy --ops %jq_ops --out-dir %t.a --dump-ir
// RUN: jq-compile --calibration %cost_cc90_4sm %inputs/internal.mlir --target %jq_targets/sm90a.yaml --device %inputs/device_cc90_4sm.json --policy %jq_policy --ops %jq_ops --out-dir %t.b --dump-ir
// RUN: diff -r %t.a %t.b
// RUN: FileCheck %s --input-file=%t.a/kernel.cu

// CHECK: namespace b1
// CHECK: inline constexpr int Grid = 4;
// CHECK: __device__ const int offsets[] = {0, 1, 2, 3, 4};
// CHECK: __device__ const Entry table[]
// CHECK: __launch_bounds__(384, 1) void jq_moe_b1
// CHECK: __launch_bounds__(384, 1) void jq_moe_b256
