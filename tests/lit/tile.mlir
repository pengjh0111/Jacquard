// RUN: for m in qwen glm; do for n in 1 4 8; do %layer $m $n > %t.$m.$n || exit 1; jq-opt \
// RUN:   %t.$m.$n --jq-attach-specs="gpu=%jq_targets/gpu/sm90.yaml sms=13 ranks=$n \
// RUN:   link=%jq_targets/link/nvlink.yaml" %tile > %t.out || exit 1; FileCheck %s \
// RUN:   --implicit-check-not=moe_layer < %t.out || exit 1; done; done
// CHECK: tileview.action @encode encode
// CHECK: tileview.action @count count
// CHECK: tileview.action @fc1::@load_x copy
// CHECK-SAME: writers = [@count]
// CHECK: tileview.action @fc1::@mma mma
// CHECK-SAME: scope = "mbarrier", writers = [@fc1::@load_x]
// CHECK-SAME: writers = [@fc1::@load_w]
// CHECK: tileview.action @fc1::@finish finish
// CHECK: math.exp
// CHECK: tileview.action @fc2::@load_x copy
// CHECK-SAME: count = 2 : i64, from = "self", ranks = 1 : i64, rows = 64 : i64, scope = "counter", writers = [@fc1::@finish]
// CHECK: tileview.action @combine combine
// CHECK-SAME: count = "all_tiles"
// CHECK-SAME: writers = [@fc2::@finish]
// RUN: jq-opt %t.glm.4 --jq-attach-specs="gpu=%jq_targets/gpu/sm90.yaml sms=13 ranks=4 \
// RUN:   link=%jq_targets/link/nvlink.yaml" --jq-graph-to-tile \
// RUN:   --jq-tile-decompose="tile=64x128:direct ops=%jq_ops" --jq-tile-events | FileCheck %s \
// RUN:   --check-prefix=DIRECT
// DIRECT-NOT: @pull
// DIRECT: @fc1::@load_x copy
// DIRECT-SAME: scope = "flag", writers = [@encode]
// DIRECT: @fc4::@finish finish
// DIRECT: @combine combine
// DIRECT-SAME: writers = [@fc4::@finish]

// A stage starts on a 1024-byte swizzle boundary. Rows in transit and epilogue staging add up.
// RUN: for t in 64x256 128x256; do jq-opt %t.qwen.4 --jq-attach-specs="gpu=%jq_targets/gpu/sm90.yaml \
// RUN:   sms=13 ranks=4 link=%jq_targets/link/nvlink.yaml" --jq-graph-to-tile \
// RUN:   --jq-tile-decompose="tile=$t:hbm ops=%jq_ops" | FileCheck %s --check-prefix=T$t || exit 1; done
// T64x256: jq.tile = {{.*}}scratch = 8192 : i64, {{.*}}smem = 172032 : i64, stages = 4 : i64, transit = 17536 : i64
// T128x256: jq.tile = {{.*}}scratch = 16384 : i64, {{.*}}smem = 153600 : i64, stages = 3 : i64, transit = 17536 : i64
