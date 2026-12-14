// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-to-warp | jq-opt | FileCheck %s
// RUN: sed 's/compute_wgs: 2/compute_wgs: 1/;s/bm: 128/bm: 64/' %jq_policy > %t.1
// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%t.1 ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-to-warp | jq-opt | FileCheck %s --check-prefix=ONE
// RUN: sed 's/compute_wgs: 2/compute_wgs: 3/;s/bm: 128/bm: 192/' %jq_policy > %t.3
// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%t.3 ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-to-warp | jq-opt | FileCheck %s --check-prefix=THREE

// CHECK: jq_warp.config @cfg0 warps(12) attributes {realloc}
// CHECK-NEXT: jq_warp.role @controller controller warps(0, 1) regs(40)
// CHECK-NEXT: jq_warp.role @load_weights memory warps(1, 2) regs(40)
// CHECK-NEXT: jq_warp.role @load_activations memory warps(2, 3) regs(40)
// CHECK-NEXT: jq_warp.role @idle idle warps(3, 4) regs(40)
// CHECK-NEXT: jq_warp.role @compute compute warps(4, 12) regs(232)
// CHECK: jq_warp.channel @tasks fill(st_shared) stages(8) slot_bytes(64) producer(@controller) consumers [@load_weights, @load_activations, @compute] arrivals(10)
// CHECK-NEXT: jq_warp.channel @weights fill(tma) stages(4) slot_bytes(16384) producer(@load_weights) consumers [@compute] arrivals(8)
// CHECK-NEXT: jq_warp.channel @activations fill(cp_async) stages(3) slot_bytes(32768) producer(@load_activations) consumers [@compute] arrivals(8)
// CHECK: jq_warp.family @router
// CHECK-SAME: args(var(r), var(s), var(tb), len, kb0, nkb)
// CHECK: jq_warp.role_body @load_weights
// CHECK: jq_warp.for_k blocks(32) k(split(s, 4))
// CHECK: jq_warp.call @tma_load_tile
// CHECK: jq_warp.role_body @load_activations
// CHECK: jq_warp.call @gather_rows
// CHECK: jq_warp.role_body @compute
// CHECK: jq_warp.chain_begin @mma_chain_ss
// CHECK: jq_warp.chain_step(@weights, @activations)
// CHECK: jq_warp.chain_end
// CHECK: jq_warp.call @epi_store_f32
// CHECK: jq_warp.family @topk
// CHECK-SAME: args(t0, count)
// CHECK: jq_warp.call @topk_select
// CHECK: jq_warp.family @w13
// CHECK-SAME: args(var(e), var(g), slot0, len)
// CHECK: jq_warp.role_body @load_weights
// CHECK: jq_warp.for_k blocks(32) k(all)
// CHECK: jq_warp.call @tma_load_tile
// CHECK: jq_warp.role_body @load_activations
// CHECK: jq_warp.call @gather_rows
// CHECK: jq_warp.role_body @compute
// CHECK: jq_warp.chain_begin @mma_chain_ss
// CHECK: jq_warp.chain_step(@weights, @activations)
// CHECK: jq_warp.chain_end
// CHECK: jq_warp.call @epi_swiglu_store
// CHECK: jq_warp.family @w2
// CHECK-SAME: args(var(e), var(g), slot0, len)
// CHECK: jq_warp.role_body @load_weights
// CHECK: jq_warp.for_k blocks(12) k(all)
// CHECK: jq_warp.call @tma_load_tile
// CHECK: jq_warp.role_body @load_activations
// CHECK: jq_warp.wait_event @ev_h1[var(e)] target(<per_chain, 12>)
// CHECK: jq_warp.call @gather_rows
// CHECK: jq_warp.role_body @compute
// CHECK: jq_warp.chain_begin @mma_chain_ss
// CHECK: jq_warp.chain_step(@weights, @activations)
// CHECK: jq_warp.chain_end
// CHECK: jq_warp.call @epi_store_f32
// CHECK: jq_warp.family @combine
// CHECK-SAME: args(t0, count)
// CHECK: jq_warp.call @combine_rows
// ONE: jq_warp.role @compute compute warps(4, 8) regs(256)
// ONE: jq_warp.channel @tasks {{.*}}arrivals(6)
// ONE: jq_warp.channel @weights {{.*}}arrivals(4)
// ONE: jq_warp.channel @activations {{.*}}arrivals(4)
// THREE: jq_warp.role @compute compute warps(4, 16) regs(152)
// THREE: jq_warp.channel @tasks {{.*}}arrivals(14)
// THREE: jq_warp.channel @weights {{.*}}arrivals(12)
// THREE: jq_warp.channel @activations {{.*}}arrivals(12)
