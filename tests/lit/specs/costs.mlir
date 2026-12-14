// RUN: jq-opt %s --jq-attach-specs="target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops calibration=%inputs/calibration_synthetic.json" --jq-test-cost-model | FileCheck %s
// RUN: sed 's/stream 20480/stream 4096/' %s | not jq-opt --jq-attach-specs="target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops calibration=%inputs/calibration_synthetic.json" --jq-test-cost-model 2>&1 | FileCheck %s --check-prefix=RANGE
module attributes {jq.queries=["stream 20480", "first hbm", "step ss", "hop cluster", "claim", "dispatch", "ring", "variants", "move cta 4096", "reduce slots 5 4096", "share cluster 5 1000", "retention default 1536 500", "gap", "pdl"]} {}
// CHECK: stream 20480 = 9.00
// CHECK-NEXT: first hbm = 1000.00
// CHECK-NEXT: step ss = 120.00
// CHECK-NEXT: hop cluster = 400.00
// CHECK-NEXT: claim = 500.00
// CHECK-NEXT: dispatch = 200.00
// CHECK-NEXT: ring = 6.00
// CHECK-NEXT: variants = 32.00
// CHECK-NEXT: move cta 4096 = 300.00
// CHECK-NEXT: reduce slots 5 4096 = 400.00
// CHECK-NEXT: share cluster 5 1000 = 2.00
// CHECK-NEXT: retention default 1536 500 = 0.75
// CHECK-NEXT: gap = 2000.00
// CHECK-NEXT: pdl = -100.00
// RANGE: cost model: stream.rate axis 0 value 4096 outside [8192, 32768]
