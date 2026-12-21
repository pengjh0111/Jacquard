// RUN: sed 's/code_budget: .*/code_budget: 200/' %jq_policy >%t.policy
// RUN: jq-compile --probes %probes --calibration %cost_cc90_4sm %inputs/internal.mlir --target %jq_targets/sm90a.yaml --device %inputs/device_cc90_4sm.json --policy %t.policy --ops %jq_ops --out-dir %t.a
// RUN: FileCheck %s --input-file=%t.a/kernel.cu
// RUN: jq-compile --probes %probes --calibration %cost_cc90_4sm %inputs/internal.mlir --target %jq_targets/sm90a.yaml --device %inputs/device_cc90_4sm.json --policy %jq_policy --ops %jq_ops --out-dir %t.b --schedule %t.a/schedule.json
// A resolved schedule constrains the search to its selected resource layout.
// RUN: diff -r -x compile_report.json %t.a %t.b
// RUN: python3 -c "import json,sys; a,b=[json.load(open(p+'/compile_report.json')) for p in sys.argv[1:]]; full=a.pop('layout_search'); forced=b.pop('layout_search'); assert a==b and forced and all(x in full for x in forced)" %t.a %t.b
// CHECK: struct Config
// CHECK: operator()<8,1>
// CHECK-NOT: operator()<16,1>
// CHECK: void jq_moe(const __grid_constant__ KernelParams p)
// CHECK: struct Config
// CHECK-NOT: operator()<8,1>
// CHECK: operator()<16,1>
// CHECK: operator()<32,1>
// CHECK: void jq_moe_1(const __grid_constant__ KernelParams p)
