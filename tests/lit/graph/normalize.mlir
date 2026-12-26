// RUN: jq-opt %inputs/internal.mlir --jq-graph-normalize | FileCheck %s --check-prefix=INTERNAL
// RUN: jq-opt %inputs/external.mlir --jq-graph-normalize | FileCheck %s --check-prefix=EXTERNAL
// RUN: jq-opt %s --jq-graph-normalize --verify-diagnostics

// INTERNAL-NOT: dynamic_graph.router_topk
// INTERNAL: %[[R:.*]]:3 = dynamic_graph.moe_layer %arg0 router(%arg1) experts(%arg2, %arg3)
// INTERNAL-SAME: #dynamic_graph.routing<mode = internal, top_k = 8, score = softmax, renorm = true, logits = bf16>
// INTERNAL-NEXT: return %[[R]]#0, %[[R]]#1, %[[R]]#2
// EXTERNAL: dynamic_graph.moe_layer %arg0 routed(%arg1, %arg2) experts(%arg3, %arg4) shared(%arg5, %arg6)
// EXTERNAL-SAME: #dynamic_graph.routing<mode = external, top_k = 6>

// expected-error @+1 {{jq-graph-normalize: unsupported pattern at func.func}}
func.func @empty() { return }
