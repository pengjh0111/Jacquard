// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events | FileCheck %s --check-prefix=INT
// RUN: jq-opt %inputs/external.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events | FileCheck %s --check-prefix=EXT
// RUN: jq-opt %inputs/external.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile | sed '/jq_tile.store.*@h1 /s/csr_slots/csr_pairs/' > %t
// RUN: not jq-opt %t --jq-tile-events 2>&1 | FileCheck %s --check-prefix=ERROR

// INT: jq_tile.event @ev_partials [token_blocks]
// INT-NEXT: jq_tile.event @ev_topk_ids []
// INT-NEXT: jq_tile.event @ev_h1 [128]
// INT-NEXT: jq_tile.event @ev_staging [tokens]
// INT-NEXT: jq_tile.route_plan @plan reads(@topk_ids) after(@ev_topk_ids) target(<token_tasks, 16>)
// INT: jq_tile.notify @ev_partials[var(tb)]
// INT: jq_tile.wait @ev_partials[block_of(t)] target(<const, 8>)
// INT: jq_tile.notify @ev_topk_ids
// INT: jq_tile.notify @ev_h1[var(e)]
// INT: jq_tile.wait @ev_h1[var(e)] target(<per_chain, 12>)
// INT: jq_tile.notify @ev_staging[rows(csr_tokens[e, c])]
// INT: jq_tile.wait @ev_topk_ids target(<token_tasks, 16>)
// INT-NEXT: jq_tile.wait @ev_staging[tokens(t)] target(<per_pair, 16>)
// EXT: jq_tile.event @ev_h1s [token_blocks]
// EXT-NEXT: jq_tile.event @ev_h1 [64]
// EXT-NEXT: jq_tile.event @ev_staging [tokens]
// EXT-NEXT: jq_tile.route_plan @plan reads(@topk_ids)
// EXT: jq_tile.notify @ev_h1s[var(tb)]
// EXT: jq_tile.notify @ev_h1[var(e)]
// EXT: jq_tile.wait @ev_h1s[var(tb)] target(<const, 8>)
// EXT: jq_tile.notify @ev_staging[rows(dense[tb])]
// EXT: jq_tile.wait @ev_h1[var(e)] target(<per_chain, 4>)
// EXT: jq_tile.notify @ev_staging[rows(csr_tokens[e, c])]
// EXT: jq_tile.wait @ev_staging[tokens(t)] target(<per_pair, 8, shared = 8>)
// ERROR: jq-tile-events: no event rule for @w13 (csr_pairs) -> @w2 (csr_slots) on @h1
