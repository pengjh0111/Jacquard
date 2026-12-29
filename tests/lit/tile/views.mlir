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
// MISSING: missing dependency expert_rows via @hidden
// RUN: sed 's/band_channels = 32/band_channels = 64/' %t | not jq-opt --jq-choose-capabilities --jq-tile-to-warp 2>&1 | FileCheck %s --check-prefix=BAND
// BAND: invalid or duplicate hidden band coverage
// RUN: echo '{"compile":{"hidden":"full"}}' >%t.json
// RUN: jq-opt %t --jq-choose-capabilities="schedule=%t.json" --jq-tile-to-warp --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.full" -o /dev/null
// RUN: jq-opt %t --jq-choose-capabilities --jq-tile-to-warp --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.slice" -o /dev/null
// RUN: grep 'int bandWords=0;' %t.full/kernel.cu
// RUN: grep 'int bandWords=1;' %t.slice/kernel.cu
// RUN: cmp %t.full/runtime.bin %t.slice/runtime.bin
// RUN: sed '/goal valid_pairs$/d' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=SLOTS
// SLOTS: missing dependency valid_pairs
// RUN: sed '/@plan -> @down/d' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=LOCAL
// LOCAL: missing dependency local
// RUN: sed '/goal shared_rows$/d' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=SHARED
// SHARED: missing dependency shared_rows
// RUN: sed '/goal valid_tokens$/d' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=TOKENS
// TOKENS: missing dependency valid_tokens
// RUN: sed '/goal valid_tokens$/p' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=DUP
// DUP: unexpected or duplicate dependency valid_tokens
// RUN: sed 's/shared @shared_out ->/->/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=MERGE
// MERGE: shared reduction input disagrees with layer
// RUN: sed 's/lines \[@up, @down\]/lines [@up]/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=LINES
// LINES: missing routed line
// RUN: sed 's/@up @w13, @x ->/@up @w13, @out ->/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=INPUT
// INPUT: wrong activation source
// RUN: sed 's/@slots slots \[pairs,/@slots slots [tokens,/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=AXIS
// AXIS: incorrect token/slot domain
// RUN: sed '/@x input abi(x)/s/bf16/f16/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=TYPE
// RUN: sed '/@hidden h /s/bf16/f16/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=TYPE
// TYPE: operand dtype disagrees with layer
// RUN: sed '/@w13 weight/s/gate_up_interleave, 8/gate_up_interleave, 4/' %t | not jq-opt --jq-choose-capabilities --jq-tile-to-warp 2>&1 | FileCheck %s --check-prefix=GROUP
// GROUP: interleave group does not match target stride
// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-events >%t.internal
// RUN: sed '/goal router_units$/d' %t.internal | not jq-opt 2>&1 | FileCheck %s --check-prefix=LOGITS
// LOGITS: missing dependency router_units
// RUN: sed '/tileview.select/s/ k [0-9]* score/ k 1 score/' %t.internal | not jq-opt 2>&1 | FileCheck %s --check-prefix=SELECT
// SELECT: selector route bindings or top-k disagree with layer
// RUN: sed 's/grouped, read, 1, 0, 256/grouped, read, 1, 64, 256/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=ONE
// ONE: producer and consumer disagree on activation subrange
// RUN: sed 's/grouped, read, 1, 0, 256/grouped, read, 1, 1, 256/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=ALIAS
// RUN: sed -E 's/(grouped, (read|exclusive), 1, )0, 256/\164, 256/g' %t | jq-opt --jq-choose-capabilities --jq-tile-to-warp --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.offset" -o /dev/null
// RUN: cmp %t.offset/runtime.bin %t.slice/runtime.bin
// RUN: python -c 'import json,sys; a,b=[json.load(open(p))["activation_maps"][0] for p in sys.argv[1:]]; sys.exit(not (b[0]-a[0]==128 and a[1:]==b[1:]))' %t.slice/manifest.json %t.offset/manifest.json
// RUN: sed 's/band_channels = 32 : i64/band_channels = 32 : i64, read_ranges = array<i64: 0, 128, 128, 256>/' %t >%t.halves
// RUN: jq-opt %t.halves --jq-choose-capabilities --jq-tile-to-warp --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.cut" -o %t.plan
// RUN: grep 'int readParts=2;' %t.cut/kernel.cu
// RUN: cmp %t.slice/runtime.bin %t.cut/runtime.bin
// RUN: sed 's/128, 128, 256/128, 129, 256/' %t.halves | not jq-opt 2>&1 | FileCheck %s --check-prefix=HOLE
// RUN: sed 's/128, 128, 256/128, 127, 256/' %t.halves | not jq-opt 2>&1 | FileCheck %s --check-prefix=HOLE
// HOLE: read_ranges gap, overlap or bounds at channel 128
// RUN: sed 's/128, 128, 256/64, 64, 256/' %t.halves | not jq-opt --jq-choose-capabilities --jq-tile-to-warp 2>&1 | FileCheck %s --check-prefix=CUT
// CUT: read_ranges does not match equal page cuts
// RUN: sed 's/read_parts = 2/read_parts = 1/' %t.plan | not jq-opt 2>&1 | FileCheck %s --check-prefix=LINK
// LINK: read_parts disagrees with lease read_ranges
// Physical padding changes the TMA stride and the writer, preserving logical K.
// RUN: sed -E 's/(grouped, (read|exclusive), 1, )0, 256/\164, 320/g' %t >%t.padded
// RUN: jq-opt %t.padded --jq-choose-capabilities --jq-tile-to-warp --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.pitch" -o /dev/null
// RUN: grep 'int hiddenPitch=320;' %t.pitch/kernel.cu
// RUN: grep 'int intermediate=256;' %t.pitch/kernel.cu
// RUN: cmp %t.pitch/runtime.bin %t.slice/runtime.bin
// RUN: python -c 'import json,sys; m=json.load(open(sys.argv[1])); o,n,p,_,_=m["activation_maps"][0]; a,b=m["workspace"]["buffers"]["hidden"]; sys.exit(not (o-a==128 and p==320 and b==128+n*p*2))' %t.pitch/manifest.json
// RUN: sed 's/grouped, read, 1, 64, 320/grouped, read, 1, 64, 256/' %t.padded | not jq-opt 2>&1 | FileCheck %s --check-prefix=ONE
// RUN: sed 's/64, 320, 16>/64, 192, 16>/g' %t.padded | not jq-opt 2>&1 | FileCheck %s --check-prefix=ALIAS
// RUN: sed 's/64, 320, 16>/64, 321, 16>/g' %t.padded | not jq-opt 2>&1 | FileCheck %s --check-prefix=ALIAS
// RUN: sed 's/64, 320, 16>/64, 2147483648, 16>/g' %t.padded | not jq-opt 2>&1 | FileCheck %s --check-prefix=ALIAS
// A segment maps [previous end, end) to [base, base + length).
// RUN: sed -E '/tileview.contract .*experts routed/s/\{/{hidden_segments = array<i64: 64, 256, 256, 0>, /' %t.padded >%t.segments
// RUN: jq-opt %t.segments --jq-choose-capabilities --jq-tile-to-warp --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.segment" -o /dev/null
// RUN: grep 'using HiddenColumns = jq::ColumnMap<64, 256, 256, 0>;' %t.segment/kernel.cu
// RUN: cmp %t.segment/runtime.bin %t.slice/runtime.bin
// RUN: sed 's/64, 256, 256, 0/64, 128, 256, 0/' %t.segments | not jq-opt 2>&1 | FileCheck %s --check-prefix=OVERLAP
// OVERLAP: hidden_segments overlapping writes at column 128
// RUN: sed 's/64, 256, 256, 0/64, 320, 256, 0/' %t.segments | not jq-opt 2>&1 | FileCheck %s --check-prefix=BOUNDS
// RUN: sed 's/64, 256, 256, 0/32, 256, 256, 0/' %t.segments | not jq-opt 2>&1 | FileCheck %s --check-prefix=BOUNDS
// BOUNDS: hidden_segments invalid panel or bounds
// RUN: sed 's/64, 256, 256, 0/64, 256, 192, 0/' %t.segments | not jq-opt 2>&1 | FileCheck %s --check-prefix=PARTIAL
// PARTIAL: hidden_segments incomplete through 192 of 256
// RUN: sed '/tileview.contract @up /s/hidden_segments = array<i64: 64, 256, 256, 0>, //' %t.segments | not jq-opt 2>&1 | FileCheck %s --check-prefix=MISMATCH
// MISMATCH: producer and consumer disagree on hidden_segments
// RUN: sed '/tileview.contract .*experts none/s/{/{hidden_segments = array<i64: 64, 0>, /' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=PRIVATE
// PRIVATE: hidden_segments requires routed end/base pairs
