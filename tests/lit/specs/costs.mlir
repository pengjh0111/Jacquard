// RUN: jq-opt %s --jq-attach-specs="target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops calibration=%inputs/calibration_synthetic.json" --jq-test-cost-model | FileCheck %s
// RUN: sed 's/stream.rate 20480/stream.rate 4096/' %s | not jq-opt --jq-attach-specs="target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops calibration=%inputs/calibration_synthetic.json" --jq-test-cost-model 2>&1 | FileCheck %s --check-prefix=RANGE
module attributes {jq.queries=["stream.rate 20480 114688 0.625", "step.ss 1.5 64", "pool.pair", "control.round 4", "strategy.tma 8 1024", "lease.cas", "reconf.a_to_b_ns", "reduce.sum 2 2048", "opening", "dispatch", "unit.w13_8_1_stream_compute_page"]} {}
// CHECK: stream.rate 20480 114688 0.625 = 9.00
// CHECK: step.ss 1.5 64 = 120.00
// CHECK: pool.pair = 50.00
// CHECK: control.round 4 = 500.00
// CHECK: strategy.tma 8 1024 = 60.00
// CHECK: lease.cas = 25.00
// CHECK: reconf.a_to_b_ns = 100.00
// CHECK: reduce.sum 2 2048 = 200.00
// CHECK: opening = 1400.00
// CHECK: dispatch = 100.00
// CHECK: unit.w13_8_1_stream_compute_page = 137.00
// RANGE: cost model: stream.rate axis 0 value 4096 outside [8192, 32768]
