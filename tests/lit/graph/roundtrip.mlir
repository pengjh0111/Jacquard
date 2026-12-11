// RUN: jq-opt %inputs/internal.mlir | jq-opt | FileCheck %s --check-prefix=INTERNAL
// RUN: jq-opt %inputs/external.mlir | jq-opt | FileCheck %s --check-prefix=EXTERNAL
// RUN: jq-opt %s | jq-opt | FileCheck %s --check-prefix=NORMAL

// INTERNAL: jq_graph.router_topk
// INTERNAL-SAME: logits_type = bf16
// INTERNAL-SAME: #jq_graph.score<softmax>
// INTERNAL: jq_graph.moe_experts
// EXTERNAL: jq_graph.moe_experts {{.*}} shared(%arg5, %arg6)
// NORMAL: jq_graph.moe_layer %arg0 routed(%arg1, %arg2) experts(%arg3, %arg4)
// NORMAL-SAME: #jq_graph.routing<mode = external, top_k = 1>

func.func @external(%x: tensor<?x64xf16>, %ids: tensor<?x1xi32>, %weights: tensor<?x1xf32>,
                    %w13: !jq_graph.weight<1x128x64xf16, #jq_graph.layout<gate_up_interleave, 8>>,
                    %w2: !jq_graph.weight<1x64x64xf16, #jq_graph.layout<row_major>>)
    -> tensor<?x64xf16> {
  %out = jq_graph.moe_layer %x routed(%ids, %weights) experts(%w13, %w2)
    {activation = #jq_graph.act<silu_mul>, routing = #jq_graph.routing<mode = external, top_k = 1>}
    : (tensor<?x64xf16>, tensor<?x1xi32>, tensor<?x1xf32>,
       !jq_graph.weight<1x128x64xf16, #jq_graph.layout<gate_up_interleave, 8>>,
       !jq_graph.weight<1x64x64xf16, #jq_graph.layout<row_major>>) -> tensor<?x64xf16>
  return %out : tensor<?x64xf16>
}
