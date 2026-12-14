// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%cost_cc120_test target=%jq_targets/sm120a.yaml device=%inputs/device_cc120_test.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-decompose --jq-tile-to-warp 2>&1 | FileCheck %s

// CHECK: no registered op for jq_warp.step (mma.family=warp_sync, a=bf16, b=bf16, acc=f32)
