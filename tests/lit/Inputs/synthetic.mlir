module attributes {jq.buckets = array<i64: 1, 3, 17, 64, 300>} {
  func.func @layer(%x: tensor<?x1536xbf16> {jq.input = "x"},
                   %w_router: !dynamic_graph.weight<40x1536xbf16> {jq.param = "jq_w_router"},
                   %w13: !dynamic_graph.weight<40x640x1536xbf16> {jq.param = "jq_w13"},
                   %w2: !dynamic_graph.weight<40x1536x320xbf16> {jq.param = "jq_w2"})
      -> (tensor<?x1536xbf16> {jq.output = "out"},
          tensor<?x5xi32> {jq.output = "topk_ids"},
          tensor<?x5xf32> {jq.output = "topk_weights"}) {
    %ids, %tw = dynamic_graph.router_topk %x, %w_router
        {top_k = 5 : i64, score = #dynamic_graph.score<softmax>, renorm = false, logits_type = f32}
        : (tensor<?x1536xbf16>, !dynamic_graph.weight<40x1536xbf16>)
        -> (tensor<?x5xi32>, tensor<?x5xf32>)
    %y = dynamic_graph.moe_experts %x, %ids, %tw, %w13, %w2 {activation = #dynamic_graph.act<silu_mul>}
        : (tensor<?x1536xbf16>, tensor<?x5xi32>, tensor<?x5xf32>,
           !dynamic_graph.weight<40x640x1536xbf16>, !dynamic_graph.weight<40x1536x320xbf16>)
        -> tensor<?x1536xbf16>
    return %y, %ids, %tw : tensor<?x1536xbf16>, tensor<?x5xi32>, tensor<?x5xf32>
  }
}
