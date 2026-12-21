// RUN: python3 -c "import json,sys; d=json.load(open(sys.argv[1])); g=d['groups']; del g['dispatch'],g['prologue']; print(json.dumps(d))" %cost_cc90_4sm >%t.cost
// RUN: echo '{"compile":{"kernel":{"warpgroups":3},"fragments":{"capacity":1},"pool":{"window":2,"page_k":[64,64]},"variants":[{"family":"row","N":8,"S":1},{"family":"row","N":8,"S":2}],"route":[{"end":256,"form":"gemv","splits":1}]}}' >%t.fixed
// RUN: jq-compile --sample-opening --schedule %t.fixed --probes %probes --calibration %t.cost %inputs/internal.mlir --target %jq_targets/sm90a.yaml --device %inputs/device_cc90_4sm.json --policy %jq_policy --ops %jq_ops --out-dir %t.sample
// RUN: python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert not d['predictions'] and not d['layout_search']" %t.sample/compile_report.json
// RUN: not jq-compile --schedule %t.fixed --probes %probes --calibration %t.cost %inputs/internal.mlir --target %jq_targets/sm90a.yaml --device %inputs/device_cc90_4sm.json --policy %jq_policy --ops %jq_ops --out-dir %t.rejected 2>&1 | FileCheck %s
// CHECK: missing group dispatch
// RUN: not jq-compile --sample-opening --probes %probes --calibration %t.cost %inputs/internal.mlir --target %jq_targets/sm90a.yaml --device %inputs/device_cc90_4sm.json --policy %jq_policy --ops %jq_ops --out-dir %t.auto 2>&1 | FileCheck %s --check-prefix=FIXED
// FIXED: jq-calibrate requires fixed groups
