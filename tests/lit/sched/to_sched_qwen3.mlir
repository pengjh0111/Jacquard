// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-to-warp --jq-warp-to-sched | jq-opt | FileCheck %s

// CHECK: jq_sched.kernel @jq_moe_layer config(@cfg0) grid(132) threads(384) smem_bytes({{[0-9]+}}) placement(round_robin)
// CHECK-NEXT: jq_sched.phase @router family(@router) static
// CHECK-NEXT: jq_sched.phase @topk family(@topk) static
// CHECK-NEXT: jq_sched.plan @plan wait(@ev_topk_ids
// CHECK-NEXT: jq_sched.phase @w13 family(@w13) tile_rr{{$}}
// CHECK-NEXT: jq_sched.phase @w2 family(@w2) tile_rr{{$}}
// CHECK-NEXT: jq_sched.phase @combine family(@combine) static
// CHECK-NEXT: jq_sched.events
// CHECK-NEXT: jq_sched.workspace
// CHECK-NEXT: jq_sched.smem
// CHECK-SAME: activations =
// CHECK-SAME: tasks =
// CHECK-SAME: weights =
