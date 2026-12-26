// RUN: jq-opt %inputs/internal.mlir %program >%t
// RUN: jq-opt %t | FileCheck %s
// RUN: jq-opt %inputs/external.mlir %program | jq-opt | FileCheck %s --check-prefix=EXT
// RUN: jq-opt %inputs/small_f16.mlir %program | jq-opt | FileCheck %s --check-prefix=F16
// RUN: jq-opt %inputs/synthetic.mlir %program | jq-opt | FileCheck %s --check-prefix=SYN
// RUN: sed 's/index pair/index token/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=INDEX
// RUN: sed 's/@up, @down/@router, @down/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=ROUTE
// RUN: sed 's/k 8 score/k 0 score/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=TOPK
// RUN: sed 's/-> @out k 8/-> @out k 0/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=BLOCK
// CHECK: tileview.buffer @local_ids route_ids [tokens, 8] i32
// CHECK: tileview.buffer @local_weights route_weights [tokens, 8] f32
// CHECK: tileview.buffer @hidden h [pairs, 768] bf16
// CHECK: tileview.buffer @slots slots [pairs, 2048] bf16
// CHECK: tileview.contract @router @w_router, @x -> @logits experts none tokens all index token finish logits rows 128 depth 2048
// CHECK: tileview.select @selection @logits -> @topk_ids, @topk_w k 8 score <softmax>
// CHECK: tileview.plan @plan reads @topk_ids, @topk_w lines [@up, @down]
// CHECK: tileview.contract @up @w13, @x -> @hidden experts routed tokens routed index token finish swiglu rows 1536 depth 2048
// CHECK: tileview.contract @down @w2, @hidden -> @slots experts routed tokens routed index pair finish weighted_slot rows 2048 depth 768
// CHECK: tileview.combine @merge @slots, @topk_ids -> @out k 8
// EXT-NOT: tileview.select
// EXT: tileview.contract @shared_up @ws13, @x -> @shared_h experts none tokens all index token finish swiglu rows 1024 depth 1024
// EXT: tileview.contract @shared_down @ws2, @shared_h -> @shared_out experts none tokens all index token finish shared_slot rows 1024 depth 512
// EXT: tileview.combine @merge @slots, @topk_ids shared @shared_out -> @out k 6
// F16: @hidden h [pairs, 448] f16
// F16: finish weighted_slot rows 704 depth 448
// SYN: finish swiglu rows 640 depth 1536
// SYN: finish weighted_slot rows 1536 depth 320
// INDEX: inconsistent expert, token or activation indexing
// ROUTE: expected routed contract @router
// TOPK: expected logits, output buffers and positive top-k
// BLOCK: expected valid combine bindings and top-k
