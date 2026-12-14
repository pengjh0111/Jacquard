// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-events >%t
// RUN: jq-opt %t | FileCheck %s
// RUN: jq-opt %inputs/small_f16.mlir %program --jq-tile-events | FileCheck %s
// RUN: jq-opt %inputs/synthetic.mlir %program --jq-tile-events | FileCheck %s
// RUN: jq-opt %inputs/external.mlir %program --jq-tile-events | jq-opt | FileCheck %s --check-prefix=EXT
// RUN: sed 's/goal expert_rows/goal local/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=BAD
// RUN: sed 's/event @ready_up scope expert/event @ready_up scope local/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=LOCAL
// CHECK: jq_tile.dep @router -> @selection via @logits event @ready_router scope global goal router_units
// CHECK: jq_tile.dep @selection -> @plan via @topk_ids event @ready_selection scope global goal valid_tasks
// CHECK: jq_tile.dep @selection -> @plan via @topk_w event @ready_selection scope global goal valid_tasks
// CHECK: jq_tile.dep @plan -> @up via @topk_ids scope local goal local
// CHECK: jq_tile.dep @plan -> @down via @topk_ids scope local goal local
// CHECK: jq_tile.dep @up -> @down via @hidden event @ready_up scope expert goal expert_rows
// CHECK: jq_tile.dep @down -> @merge via @slots event @ready_merge scope token_row goal valid_pairs
// EXT: jq_tile.dep @shared_up -> @shared_down via @shared_h event @ready_shared_up scope global goal shared_rows
// EXT: jq_tile.dep @down -> @merge via @slots event @ready_merge scope token_row goal valid_pairs
// EXT: jq_tile.dep @shared_down -> @merge via @shared_out event @ready_merge scope token_row goal valid_tokens
// BAD: goal and event scope disagree
// LOCAL: local dependencies cannot allocate counters
// RUN: jq-opt %inputs/small_f16.mlir %program --jq-tile-events | FileCheck %s --check-prefix=F16
// RUN: jq-opt %inputs/synthetic.mlir %program --jq-tile-events | FileCheck %s --check-prefix=SYN
// F16: jq_tile.dep @up -> @down via @hidden event @ready_up scope expert goal expert_rows
// SYN: jq_tile.dep @down -> @merge via @slots event @ready_merge scope token_row goal valid_pairs
