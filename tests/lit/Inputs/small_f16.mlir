module attributes {jq.buckets = array<i64: 1, 8, 64>} {
  func.func @layer(%x: tensor<?x704xf16> {jq.input = "x"},
                   %w_router: !dynamic_graph.weight<24x704xf16> {jq.param = "jq_w_router"},
                   %w13: !dynamic_graph.weight<24x896x704xf16> {jq.param = "jq_w13"},
                   %w2: !dynamic_graph.weight<24x704x448xf16> {jq.param = "jq_w2"})
      -> (tensor<?x704xf16> {jq.output = "out"},
          tensor<?x4xi32> {jq.output = "topk_ids"},
          tensor<?x4xf32> {jq.output = "topk_weights"}) {
    %ids, %tw = dynamic_graph.router_topk %x, %w_router
        {top_k = 4 : i64, score = #dynamic_graph.score<softmax>, renorm = false, logits_type = f32}
        : (tensor<?x704xf16>, !dynamic_graph.weight<24x704xf16>)
        -> (tensor<?x4xi32>, tensor<?x4xf32>)
    %y = dynamic_graph.moe_experts %x, %ids, %tw, %w13, %w2 {activation = #dynamic_graph.act<silu_mul>}
        : (tensor<?x704xf16>, tensor<?x4xi32>, tensor<?x4xf32>,
           !dynamic_graph.weight<24x896x704xf16>, !dynamic_graph.weight<24x704x448xf16>)
        -> tensor<?x704xf16>
    return %y, %ids, %tw : tensor<?x704xf16>, tensor<?x4xi32>, tensor<?x4xf32>
  }
}
