// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile | jq-opt | FileCheck %s

// CHECK: jq_tile.layer @layer
// CHECK: jq_tile.buffer @partials
// CHECK: jq_tile.buffer @h1
// CHECK: jq_tile.buffer @staging
// CHECK: jq_tile.family @router
// CHECK: jq_tile.load_w @w_router
// CHECK: jq_tile.mma
// CHECK: jq_tile.family @topk
// CHECK: jq_tile.topk_select @partials -> @topk_ids, @topk_w
// CHECK: jq_tile.family @w13
// CHECK: jq_tile.gather @x rows(<"csr_tokens"
// CHECK: jq_tile.family @w2
// CHECK: jq_tile.store {{.*}} @staging
// CHECK: jq_tile.family @combine
