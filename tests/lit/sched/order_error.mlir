// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-to-warp | sed '/jq_warp.notify @ev_h1/i\        jq_warp.wait_event @ev_h1 target(<const, 1>)' > %t
// RUN: not jq-opt %t --jq-warp-to-sched 2>&1 | FileCheck %s

// CHECK: @ev_h1 waited in @w13 is produced by @w13 in a later or equal phase
