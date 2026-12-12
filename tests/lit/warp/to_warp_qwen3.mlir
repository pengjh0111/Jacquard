// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-to-warp | jq-opt | FileCheck %s

// CHECK: jq_warp.config @cfg0 warps(12)
// CHECK: jq_warp.role @controller controller warps(0, 1) regs(40)
// CHECK: jq_warp.role @compute compute warps(4, 12) regs(232)
// CHECK: jq_warp.channel @tasks fill(st_shared) stages(8) slot_bytes(64) producer(@controller)
// CHECK-SAME: arrivals(10)
// CHECK: jq_warp.family @w2
// CHECK: jq_warp.role_body @load_weights
// CHECK: jq_warp.call @tma_load_tile
// CHECK: jq_warp.role_body @load_activations
// CHECK: jq_warp.wait_event @ev_h1
// CHECK: jq_warp.call @gather_rows
// CHECK: jq_warp.role_body @compute
// CHECK: jq_warp.chain_begin @mma_chain_ss
// CHECK: jq_warp.chain_step(@weights, @activations)
// CHECK: jq_warp.chain_end
// CHECK: jq_warp.call @epi_store_f32
// CHECK: jq_warp.notify @ev_staging
