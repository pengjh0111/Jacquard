module attributes {jq.buckets = array<i64: 1, 16, 128>} {
  func.func @layer(%x: tensor<?x1024xbf16> {jq.input = "x"},
                   %ids: tensor<?x6xi32> {jq.input = "topk_ids"},
                   %tw: tensor<?x6xf32> {jq.input = "topk_weights"},
                   %w13: !dynamic_graph.weight<64x512x1024xbf16> {jq.param = "jq_w13"},
                   %w2: !dynamic_graph.weight<64x1024x256xbf16> {jq.param = "jq_w2"},
                   %ws13: !dynamic_graph.weight<1024x1024xbf16> {jq.param = "jq_ws13"},
                   %ws2: !dynamic_graph.weight<1024x512xbf16> {jq.param = "jq_ws2"})
      -> (tensor<?x1024xbf16> {jq.output = "out"}) {
    %y = dynamic_graph.moe_experts %x, %ids, %tw, %w13, %w2 shared(%ws13, %ws2)
      {activation = #dynamic_graph.act<silu_mul>}
      : (tensor<?x1024xbf16>, tensor<?x6xi32>, tensor<?x6xf32>,
         !dynamic_graph.weight<64x512x1024xbf16>, !dynamic_graph.weight<64x1024x256xbf16>,
         !dynamic_graph.weight<1024x1024xbf16>, !dynamic_graph.weight<1024x512xbf16>) -> tensor<?x1024xbf16>
    return %y : tensor<?x1024xbf16>
  }
}
