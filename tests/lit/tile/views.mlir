// RUN: jq-opt %inputs/external.mlir %program --jq-tile-events --jq-tile-decompose >%t
// RUN: jq-opt %t | FileCheck %s
// CHECK: tileview.plan {{.*}}packed_view = #tileview.view<grouped, exclusive, 1, 0, 1024, 16>, record_stride = 768
// CHECK: tileview.contract @up {{.*}}input_view = #tileview.view<gather, read, 0, 0, 1024, 16>
// CHECK: tileview.contract @down {{.*}}#tileview.view<scatter, exclusive, 1, 0, 1024, 16>
// CHECK: tileview.combine {{.*}}#tileview.view<reduce_slots, ordered
// CHECK: tileview.dep @up -> @down {{.*}}band_channels = 32
// RUN: sed 's/record_stride = 768/record_stride = 128/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=STRIDE
// STRIDE: incompatible record columns, grouped stride or packed view
// RUN: sed 's/scatter, exclusive/scatter, read/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=ALIAS
// ALIAS: incompatible view map, stride, version, alias or access effect
// RUN: sed 's/reduce_slots, ordered/reduce_slots, exclusive/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=ORDER
// ORDER: ordered slot reduction requires the matching record source
// RUN: sed 's/records = @plan/records = @merge/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=INDEX
// INDEX: expected routed contract
// RUN: sed 's/1024, 16>/1024, 4>/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=ALIGN
// ALIGN: vector alignment 4
// RUN: sed '/tileview.dep @up -> @down/d' %t | not jq-opt --jq-choose-capabilities --jq-tile-to-warp 2>&1 | FileCheck %s --check-prefix=MISSING
// MISSING: missing hidden producer for routed Down
// RUN: sed 's/band_channels = 32/band_channels = 64/' %t | not jq-opt --jq-choose-capabilities --jq-tile-to-warp 2>&1 | FileCheck %s --check-prefix=BAND
// BAND: invalid or duplicate hidden band coverage
// RUN: echo '{"compile":{"hidden":"full"}}' >%t.json
// RUN: jq-opt %t --jq-choose-capabilities="schedule=%t.json" --jq-tile-to-warp --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.full" -o /dev/null
// RUN: jq-opt %t --jq-choose-capabilities --jq-tile-to-warp --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.slice" -o /dev/null
// RUN: grep 'int bandWords=0;' %t.full/kernel.cu
// RUN: grep 'int bandWords=1;' %t.slice/kernel.cu
// RUN: cmp %t.full/runtime.bin %t.slice/runtime.bin
