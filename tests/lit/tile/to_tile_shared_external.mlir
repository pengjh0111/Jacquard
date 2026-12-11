// RUN: jq-opt %inputs/external.mlir --jq-attach-specs="target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile | FileCheck %s

// CHECK-NOT: @partials
// CHECK: jq_tile.buffer @h1s
// CHECK: jq_tile.buffer @staging "workspace" ["pairs + tokens", 1024]
// CHECK: jq_tile.route_plan @plan reads(@topk_ids)
// CHECK: jq_tile.family @shared_w13
// CHECK: jq_tile.family @w13
// CHECK: jq_tile.family @shared_w2
// CHECK: jq_tile.family @w2
// CHECK: jq_tile.family @combine
