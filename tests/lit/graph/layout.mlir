// RUN: split-file %s %t
// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%t/ops.json" --jq-graph-normalize --jq-graph-layout | FileCheck %s
// RUN: not jq-opt %inputs/internal.mlir --jq-graph-normalize --jq-graph-layout 2>&1 | FileCheck %s --check-prefix=ERROR

// CHECK: func.func @layer
// CHECK-SAME: !dynamic_graph.weight<128x2048xbf16, #dynamic_graph.layout<row_major>>
// CHECK-SAME: !dynamic_graph.weight<128x1536x2048xbf16, #dynamic_graph.layout<gate_up_interleave, 8>>
// CHECK-SAME: !dynamic_graph.weight<128x2048x768xbf16, #dynamic_graph.layout<row_major>>
// ERROR: jq-graph-layout: jq.target: expected a mapping

//--- ops.json
{"ops": []}
