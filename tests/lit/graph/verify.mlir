// RUN: jq-opt %s --split-input-file --verify-diagnostics

func.func @bad_router_type(%x: tensor<?x64xbf16>, %w: !jq_graph.weight<2x64xf16>) {
  // expected-error @+1 {{'jq_graph.router_topk' op router shape or element type does not match layer}}
  %ids, %weights = jq_graph.router_topk %x, %w {top_k = 1 : i64, score = #jq_graph.score<softmax>, renorm = true, logits_type = f32}
      : (tensor<?x64xbf16>, !jq_graph.weight<2x64xf16>) -> (tensor<?x1xi32>, tensor<?x1xf32>)
  return
}

// -----

func.func @bad_ids(%x: tensor<?x64xbf16>, %w: !jq_graph.weight<2x64xbf16>) {
  // expected-error @+1 {{'jq_graph.router_topk' op invalid topk_ids type}}
  %ids, %weights = jq_graph.router_topk %x, %w {top_k = 1 : i64, score = #jq_graph.score<softmax>, renorm = true, logits_type = f32}
      : (tensor<?x64xbf16>, !jq_graph.weight<2x64xbf16>) -> (tensor<?x1xi64>, tensor<?x1xf32>)
  return
}

// -----

func.func @bad_k(%x: tensor<?x64xbf16>, %w: !jq_graph.weight<2x64xbf16>) {
  // expected-error @+1 {{'jq_graph.router_topk' op top_k must be between 1 and num_experts}}
  %ids, %weights = jq_graph.router_topk %x, %w {top_k = 3 : i64, score = #jq_graph.score<softmax>, renorm = true, logits_type = f32}
      : (tensor<?x64xbf16>, !jq_graph.weight<2x64xbf16>) -> (tensor<?x3xi32>, tensor<?x3xf32>)
  return
}

// -----

func.func @bad_logits(%x: tensor<?x64xbf16>, %w: !jq_graph.weight<2x64xbf16>) {
  // expected-error @+1 {{'jq_graph.router_topk' op logits_type must equal the activation type or f32}}
  %ids, %weights = jq_graph.router_topk %x, %w {top_k = 1 : i64, score = #jq_graph.score<softmax>, renorm = true, logits_type = f16}
      : (tensor<?x64xbf16>, !jq_graph.weight<2x64xbf16>) -> (tensor<?x1xi32>, tensor<?x1xf32>)
  return
}

// -----

func.func @bad_mode(%x: tensor<?x64xbf16>, %w: !jq_graph.weight<2x64xbf16>,
                    %w13: !jq_graph.weight<2x128x64xbf16>, %w2: !jq_graph.weight<2x64x64xbf16>) {
  // expected-error @+1 {{'jq_graph.moe_layer' op router and routed operand groups must match routing mode}}
  %out = jq_graph.moe_layer %x router(%w) experts(%w13, %w2)
      {activation = #jq_graph.act<silu_mul>, routing = #jq_graph.routing<mode = external, top_k = 1>}
      : (tensor<?x64xbf16>, !jq_graph.weight<2x64xbf16>, !jq_graph.weight<2x128x64xbf16>,
         !jq_graph.weight<2x64x64xbf16>) -> tensor<?x64xbf16>
  return
}
