// RUN: echo '"jq_graph.moe_layer"() : () -> ()' | not jq-opt 2>&1 | FileCheck %s
// RUN: echo '"jq_tile.layer"() : () -> ()' | not jq-opt 2>&1 | FileCheck %s
// RUN: echo '"jq_warp.config"() : () -> ()' | not jq-opt 2>&1 | FileCheck %s
// RUN: echo '"jq_sched.kernel"() : () -> ()' | not jq-opt 2>&1 | FileCheck %s
// CHECK: unregistered dialect
