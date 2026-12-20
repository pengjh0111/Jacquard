// RUN: jq-opt %s --jq-attach-specs="target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops calibration=%inputs/calibration_synthetic.json" --jq-test-cost-model | FileCheck %s
// RUN: sed 's/stream.rate_64 118784/stream.rate_64 4096/' %s | not jq-opt --jq-attach-specs="target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops calibration=%inputs/calibration_synthetic.json" --jq-test-cost-model 2>&1 | FileCheck %s --check-prefix=RANGE
module attributes {jq.queries=["stream.rate_64 118784 0.625", "step.row_page 1.5 64 128 1", "feed.pickup", "control.round 4", "strategy.tma 8", "lease.cas", "reconf.a_to_b_ns", "reduce.sum 2 2048", "opening", "dispatch", "gather.gather 8 64"]} {}
// CHECK: stream.rate_64 118784 0.625 = 9.00
// CHECK: step.row_page 1.5 64 128 1 = 120.00
// CHECK: feed.pickup = 50.00
// CHECK: control.round 4 = 500.00
// CHECK: strategy.tma 8 = 60.00
// CHECK: lease.cas = 25.00
// CHECK: reconf.a_to_b_ns = 100.00
// CHECK: reduce.sum 2 2048 = 200.00
// CHECK: opening = 1400.00
// CHECK: dispatch = 100.00
// CHECK: gather.gather 8 64 = 137.00
// RANGE: cost model: stream.rate_64 axis 0 value 4096 outside [8192, 229376]
