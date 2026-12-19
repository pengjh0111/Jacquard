// RUN: jq-compile --calibration %cost_cc90_4sm %inputs/internal.mlir --target %jq_targets/sm90a.yaml --device %inputs/device_cc90_4sm.json --policy %jq_policy --ops %jq_ops --out-dir %t.a --dump-ir
// RUN: jq-compile --calibration %cost_cc90_4sm %inputs/internal.mlir --target %jq_targets/sm90a.yaml --device %inputs/device_cc90_4sm.json --policy %jq_policy --ops %jq_ops --out-dir %t.b --dump-ir
// RUN: diff -r %t.a %t.b
// RUN: FileCheck %s --input-file=%t.a/kernel.cu

// CHECK: struct Config
// CHECK: using Executor=jq::l2::ctrl::Expert<Config>
// CHECK: void jq_moe(KernelParams p)
// CHECK: boot.build()
// CHECK: executor.run<threadsPerGroup>
// CHECK: executor.run<warpSize>
// CHECK: events.resetLastCTA
