// RUN: jq-compile --probes %probes --calibration %cost_cc90_4sm %inputs/internal.mlir --target %jq_targets/sm90a.yaml --device %inputs/device_cc90_4sm.json --policy %jq_policy --ops %jq_ops --out-dir %t.a
// RUN: jq-compile --probes %probes --calibration %cost_cc90_4sm %inputs/internal.mlir --target %jq_targets/sm90a.yaml --device %inputs/device_cc90_4sm.json --policy %jq_policy --ops %jq_ops --out-dir %t.repeat
// RUN: diff -r %t.a %t.repeat
// RUN: jq-compile --probes %probes --calibration %cost_cc90_4sm %inputs/internal.mlir --target %jq_targets/sm90a.yaml --device %inputs/device_cc90_4sm.json --policy %jq_policy --ops %jq_ops --out-dir %t.b --schedule %t.a/schedule.json
// A resolved schedule constrains the search to its selected resource layout.
// RUN: diff -r -x compile_report.json %t.a %t.b
// RUN: python3 -c "import json,sys; a,b=[json.load(open(p+'/compile_report.json')) for p in sys.argv[1:]]; full=a.pop('layout_search'); forced=b.pop('layout_search'); assert a==b and forced and all(x in full for x in forced)" %t.a %t.b
// RUN: echo '{"runtime":{"worker":{"spin":13}}}' >%t.update
// RUN: jq-compile --runtime-only --out-dir %t.b --schedule %t.update
// RUN: not cmp %t.a/runtime.bin %t.b/runtime.bin
// RUN: cmp %t.a/kernel.cu %t.b/kernel.cu
// RUN: echo '{"compile":{"pdl":false}}' >%t.compile
// RUN: not jq-compile --runtime-only --out-dir %t.b --schedule %t.compile 2>&1 | FileCheck %s
// CHECK: differs from compiled artifact
