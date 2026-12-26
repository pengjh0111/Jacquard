// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-events --jq-tile-decompose > %t
// RUN: jq-opt %t | FileCheck %s
// RUN: jq-opt %inputs/external.mlir %program --jq-tile-events --jq-tile-decompose | FileCheck %s --check-prefix=STATIC
// RUN: env JQ_DEBUG=1 jq-opt %inputs/small_f16.mlir %program --jq-tile-decompose 2>&1 | FileCheck %s --check-prefix=EXCLUDE
// RUN: jq-opt %inputs/synthetic.mlir %program --jq-tile-decompose | FileCheck %s --check-prefix=SYN
// RUN: sed 's/line, 1, 256/line, 1, 127/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=WIDTH
// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%cost_cc120_test target=%jq_targets/sm120a.yaml device=%inputs/device_cc120_test.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-decompose | FileCheck %s --check-prefix=OTHER
// CHECK: @router @w_router
// CHECK-SAME: #tileview.option<rows_gemv, 1, 1, 1, row_tile>
// CHECK-SAME: #tileview.option<mma_splitk, 1, 256, 1, row_tile>
// CHECK: @up @w13
// CHECK-SAME: channels = [#tileview.transfer<cta>, #tileview.transfer<cluster>, #tileview.transfer<global>]
// CHECK-SAME: #tileview.option<line, 1, 256, 1, page>
// CHECK-SAME: #tileview.option<line, 1, 256, 2, row_tile>
// CHECK-SAME: #tileview.option<line, 2, 128, 2, row_tile>
// CHECK-SAME: #tileview.option<token_m, 1, 128, 1, page>
// STATIC: #tileview.option<static, 1, 256, 1, row_tile>
// EXCLUDE: @down S=1 group=2 excluded: requires a pair
// SYN: @up @w13
// SYN-SAME: #tileview.option<line, 2, 128, 1, row_tile>
// SYN-NOT: #tileview.option<line, 2, 128, 2, row_tile>
// SYN: @down @w2
// WIDTH: invalid states, width or consumer count
// OTHER: #tileview.option<line, 1, 8, 1, row_tile>
