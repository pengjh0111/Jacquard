// RUN: jq-compile --probes %probes --calibration %cost_cc90_4sm %inputs/internal.mlir --target %jq_targets/sm90a.yaml --device %inputs/device_cc90_4sm.json --policy %jq_policy --ops %jq_ops --out-dir %t.a --dump-ir
// RUN: jq-compile --probes %probes --calibration %cost_cc90_4sm %inputs/internal.mlir --target %jq_targets/sm90a.yaml --device %inputs/device_cc90_4sm.json --policy %jq_policy --ops %jq_ops --out-dir %t.b --dump-ir
// RUN: diff -r %t.a %t.b
// RUN: FileCheck %s --input-file=%t.a/kernel.cu

// CHECK: struct Config
// CHECK: using Executor=jq::l2::ctrl::Expert<Config>
// CHECK: void jq_moe(const __grid_constant__ KernelParams p)
// CHECK: boot.build(boot.params,events.base+C::counts)
// CHECK: executor.execute
// CHECK: events.resetLastCTA
