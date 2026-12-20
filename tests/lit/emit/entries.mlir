// RUN: sed 's/code_budget: .*/code_budget: 200/' %jq_policy >%t.policy
// RUN: jq-compile --probes %probes --calibration %cost_cc90_4sm %inputs/internal.mlir --target %jq_targets/sm90a.yaml --device %inputs/device_cc90_4sm.json --policy %t.policy --ops %jq_ops --out-dir %t.a
// RUN: FileCheck %s --input-file=%t.a/kernel.cu
// RUN: jq-compile --probes %probes --calibration %cost_cc90_4sm %inputs/internal.mlir --target %jq_targets/sm90a.yaml --device %inputs/device_cc90_4sm.json --policy %jq_policy --ops %jq_ops --out-dir %t.b --schedule %t.a/schedule.json
// RUN: diff -r %t.a %t.b
// CHECK: struct Config
// CHECK: operator()<8,1>
// CHECK-NOT: operator()<16,1>
// CHECK: void jq_moe(const __grid_constant__ KernelParams p)
// CHECK: struct Config
// CHECK-NOT: operator()<8,1>
// CHECK: operator()<16,1>
// CHECK: operator()<32,1>
// CHECK: void jq_moe_1(const __grid_constant__ KernelParams p)
