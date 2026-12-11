module attributes {jq.buckets = array<i64: 1, 2, 4, 8, 16, 32, 64, 128, 256>} {
  func.func @layer(%x: tensor<?x2048xbf16> {jq.input = "x"},
                   %w_router: !jq_graph.weight<128x2048xbf16> {jq.param = "jq_w_router"},
                   %w13: !jq_graph.weight<128x1536x2048xbf16> {jq.param = "jq_w13"},
                   %w2: !jq_graph.weight<128x2048x768xbf16> {jq.param = "jq_w2"})
      -> (tensor<?x2048xbf16> {jq.output = "out"},
          tensor<?x8xi32> {jq.output = "topk_ids"},
          tensor<?x8xf32> {jq.output = "topk_weights"}) {
    %ids, %tw = jq_graph.router_topk %x, %w_router
        {top_k = 8 : i64, score = #jq_graph.score<softmax>, renorm = true, logits_type = bf16}
        : (tensor<?x2048xbf16>, !jq_graph.weight<128x2048xbf16>)
        -> (tensor<?x8xi32>, tensor<?x8xf32>)
    %y = jq_graph.moe_experts %x, %ids, %tw, %w13, %w2 {activation = #jq_graph.act<silu_mul>}
        : (tensor<?x2048xbf16>, tensor<?x8xi32>, tensor<?x8xf32>,
           !jq_graph.weight<128x1536x2048xbf16>, !jq_graph.weight<128x2048x768xbf16>)
        -> tensor<?x2048xbf16>
    return %y, %ids, %tw : tensor<?x2048xbf16>, tensor<?x8xi32>, tensor<?x8xf32>
  }
}
