// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events | FileCheck %s --check-prefix=INT
// RUN: jq-opt %inputs/external.mlir --jq-attach-specs="target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events | FileCheck %s --check-prefix=EXT
// RUN: jq-opt %inputs/external.mlir --jq-attach-specs="target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile | sed '/jq_tile.store.*@h1 /s/csr_slots/csr_pairs/' > %t
// RUN: not jq-opt %t --jq-tile-events 2>&1 | FileCheck %s --check-prefix=ERROR

// INT: jq_tile.event @ev_topk_ids []
// INT: jq_tile.event @ev_h1 [128]
// INT: jq_tile.event @ev_staging ["tokens"]
// INT: jq_tile.route_plan @plan reads(@topk_ids) after(@ev_topk_ids)
// INT: jq_tile.wait @ev_partials
// INT: jq_tile.notify @ev_topk_ids
// INT: jq_tile.wait @ev_h1
// INT: jq_tile.wait @ev_topk_ids
// INT: jq_tile.wait @ev_staging
// EXT: jq_tile.event @ev_h1s ["token_blocks"]
// EXT: jq_tile.wait @ev_h1s
// EXT: jq_tile.wait @ev_staging
// EXT-SAME: shared = 8
// ERROR: jq-tile-events: no event rule for @w13 (csr_pairs) -> @w2 (csr_slots) on @h1
