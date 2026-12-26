// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-capabilities > %t
// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-capabilities | diff %t -
// RUN: FileCheck %s < %t
// RUN: echo '{"schema":1,"buckets":{}}' > %t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=OLD
// RUN: echo '{"compile":{"controllers":0},"runtime":{"phi":1}}' > %t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=POOL
// RUN: echo '{"runtime":{"tables":{"strategy":[{"end":128,"width":16,"S":1,"kind":"stream","resident_width":8,"outer_width":8}]}}}' > %t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=COUNT
// RUN: echo '{"runtime":{"ablation":{"capability_masks":[255,255,255,255,255,255,255,0,255,255,255,0]}}}' > %t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=MASK
// CHECK: jq.capabilities =
// CHECK-SAME: executors
// CHECK-SAME: lease_target
// OLD: schedule v7 schema: unknown schema value, expected version 7, first unknown field buckets
// POOL: runtime.phi
// COUNT: runtime.tables.strategy: missing coverage
// MASK: runtime.ablation.capability_masks: missing complete chain group
// RUN: echo '{"runtime":{"ablation":{"strategy":"obsolete"}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=STRATEGY
// STRATEGY: runtime.ablation.strategy
// RUN: echo '{"runtime":{"tables":{"strategy":[{"end":256,"S":1,"kind":"resident","width":32,"outer_width":8,"resident_width":8}]}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=RESIDENT
// RESIDENT: resident tile exceeds resident_bytes
// RUN: echo '{"runtime":{"ablation":{"mode":"fast"}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=MODE
// MODE: runtime.ablation.mode
// RUN: echo '{"runtime":{"tables":{"mode":[1]}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=SCORE
// SCORE: runtime.tables.mode: expected array length
// RUN: echo '{"compile":{"dispatch":"queue","controllers":1,"inbox":{"capacity":1}},"runtime":{"phi":65536}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=INBOX
// INBOX: compile.inbox.capacity: insufficient space
// RUN: echo '{"runtime":{"control":{"hysteresis":[{"end":1,"ns":0}]}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=HYSTERESIS
// HYSTERESIS: runtime.control.hysteresis: missing coverage
// RUN: echo '{"compile":{"entries":[{"end":256,"widths":[8,16]}]}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=ENTRY
// ENTRY: compile.entries: must partition
// RUN: echo '{"compile":{"route":[{"end":16,"form":"gemv","splits":2},{"end":256,"form":"mma","splits":8}]},"runtime":{"ablation":{"capability_masks":[255,254,254,254,254,254,254,254,254,254,254,254]}}}' >%t.json
// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" >/dev/null
// RUN: echo '{"compile":{"route":[{"end":256,"form":"gemv","splits":0}]}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=SPLITS
// SPLITS: compile.route[0].splits
// RUN: echo '{"compile":{"route":[{"end":255,"form":"gemv","splits":1}]}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=ROUTE
// ROUTE: compile.route: missing coverage
// RUN: echo '{"runtime":{"tables":{"merge_cost":[-1,0,0,0,0,0,0,0]}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=MERGE
// MERGE: runtime.tables.merge_cost
// RUN: echo '{"runtime":{"tables":{"page_cost":[10000000,1,1,1,1,1,1,1]}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=OVERFLOW
// OVERFLOW: runtime.tables.page_cost: 32-bit phase price overflow at projection 0
// RUN: echo '{"runtime":{"lease":{"min_per_worker":0}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=MINIMUM
// MINIMUM: runtime.lease.min_per_worker
// RUN: echo '{"runtime":{"pool":{"preissue":{"depth":33}}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=PREISSUE
// PREISSUE: runtime.pool.preissue.depth
// RUN: echo '{"runtime":{"pool":{"preissue":{"fragments":0}}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=FRAMES
// FRAMES: runtime.pool.preissue.fragments
// RUN: echo '{"runtime":{"tables":{"feed":["invalid","self","self","self"]}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=FEED
// FEED: runtime.tables.feed: expected self or delegate at index 0
// RUN: echo '{"runtime":{"tables":{"feed":["delegate","delegate","delegate","delegate"]},"ablation":{"capability_masks":[224,224,224,224,224,224,224,224,224,224,224,224]}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=FED
// FED: missing feed executor
// RUN: echo '{"runtime":{"tables":{"strategy":[{"end":256,"S":1,"kind":"resident","width":8,"outer_width":8,"resident_width":8}]}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=SINGLE
// SINGLE: resident activation requires a single token block
// RUN: echo '{"runtime":{"tables":{"feed":["delegate","delegate","delegate","delegate"]},"ablation":{"capability_masks":[240,240,240,240,224,224,224,224,224,224,224,224]}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=FED
// RUN: sed 's/"stack_bytes": 0/"stack_bytes": 8/g' %probes > %t.bad
// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="probes=%t.bad calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-decompose --jq-choose-capabilities 2>&1 | FileCheck %s --check-prefix=STACK
// STACK: no legal ptxas probe

// RUN: echo '{"schema":2,"compile":{"kernel":{"page_k":64}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=V2
// V2: first unknown field compile.kernel.page_k
// RUN: echo '{"compile":{"pool":{"page_k":[96,64]}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=PAGE
// PAGE: compile.pool.page_k
// RUN: echo '{"compile":{"pool":{"unit_bytes":1}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=UNIT
// UNIT: compile.pool.unit_bytes
// RUN: echo '{"compile":{"pool":{"window":3}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=RESERVE
// RESERVE: compile.pool.window
// RUN: echo '{"runtime":{"tables":{"up_source_cost":[0,0,0,0,0,0,0,0]},"ablation":{"strategy":"packed"}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=DENSE
// DENSE: missing or overflowing Up service for packed variant
