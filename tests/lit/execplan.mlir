// RUN: %layer bf16 1 | jq-opt --jq-attach-specs="gpu=%jq_targets/gpu/sm90.yaml sms=13" \
// RUN:   %tile --jq-tile-to-warp > %t.warp
// RUN: jq-opt %t.warp --jq-check-schedule=ops=%jq_ops --jq-warp-to-sched > %t.plan
// RUN: FileCheck %s --implicit-check-not=tileview. --implicit-check-not=warp. < %t.plan
// CHECK: execplan.plan
// CHECK: execplan.fence {space = "global"}
// CHECK: execplan.wait {scope = "mbarrier", side = "full"}
// CHECK-NEXT: execplan.fence {space = "shared"}
// CHECK: execplan.call {{.*}}::Multiply
// RUN: jq-opt %t.plan --jq-emit-cuda=output=%t.cu -o /dev/null
// RUN: sed '/action @fc2::@load_x/s/cols\[0,/cols[128,/' %t.warp | \
// RUN:   jq-opt --jq-check-schedule=ops=%jq_ops --jq-warp-to-sched --jq-emit-cuda=output=%t.col -o /dev/null
// RUN: not diff %t.cu %t.col | FileCheck %s --check-prefix=COL
// COL: 128+c.k*128
// RUN: sed '/action @fc1::@load_w/s/@arg3/@arg4/' %t.warp | \
// RUN:   jq-opt --jq-check-schedule=ops=%jq_ops --jq-warp-to-sched --jq-emit-cuda=output=%t.weight -o /dev/null
// RUN: not diff %t.cu %t.weight | FileCheck %s --check-prefix=WEIGHT
// WEIGHT: > auto {{.*}}{a.v4,nullptr,&a.
// RUN: sed '/action @fc2::@load_x/s/count = 4/count = 5/' %t.warp | \
// RUN:   jq-opt --jq-check-schedule=ops=%jq_ops --jq-warp-to-sched --jq-emit-cuda=output=%t.count -o /dev/null
// RUN: not diff %t.cu %t.count | FileCheck %s --check-prefix=COUNT
// COUNT: c.waitPage({{.*}},5);
// RUN: sed '/action @fc2::@load_x/s/ arrival = {[^}]*}//' %t.warp | \
// RUN:   not jq-opt --jq-check-schedule=ops=%jq_ops 2>&1 | FileCheck %s --check-prefix=WAIT
// WAIT: R5 @fc2::@load_x missing arrival
// RUN: sed '/over/s/@fc1, @fc2/@fc2, @fc1/' %t.warp | \
// RUN:   not jq-opt --jq-check-schedule=ops=%jq_ops 2>&1 | FileCheck %s --check-prefix=ORDER
// ORDER: R5 @fc2::@load_x needs earlier writer @fc1::@finish

// The shared expert reads rows that encode wrote through the other proxy. The fence follows the wait,
// ahead of the loop.
// RUN: %layer glm 1 | jq-opt --jq-attach-specs="gpu=%jq_targets/gpu/sm90.yaml sms=13" \
// RUN:   --jq-graph-to-tile --jq-tile-decompose="tile=128x256:direct ops=%jq_ops" --jq-tile-events \
// RUN:   --jq-tile-to-warp --jq-check-schedule=ops=%jq_ops --jq-warp-to-sched | \
// RUN:   grep -A1 'fence {space = "global"}' | FileCheck %s --check-prefix=SHARED
// SHARED: execplan.for {{.*}}group = @fc3
