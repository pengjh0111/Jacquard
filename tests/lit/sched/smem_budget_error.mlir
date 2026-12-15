// RUN: sed 's/232448/16384/' %inputs/device_cc90_4sm.json > %t
// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%cost_cc90_4sm target=%jq_targets/sm90a.yaml device=%t policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp --jq-warp-to-sched 2>&1 | FileCheck %s

// CHECK: selectRing: no calibrated candidate fits the shared memory budget at depth >= 2
