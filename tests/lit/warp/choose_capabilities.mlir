// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-capabilities > %t
// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-capabilities | diff %t -
// RUN: FileCheck %s < %t
// RUN: echo '{"schema":1,"buckets":{}}' > %t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=OLD
// RUN: echo '{"runtime":{"phi":1}}' > %t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=POOL
// RUN: echo '{"runtime":{"tables":{"strategy":[{"end":128,"width":16}]}}}' > %t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=COUNT
// RUN: echo '{"runtime":{"ablation":{"capability_masks":[255,255,255,255,255,255,255,0,255,255,255,0]}}}' > %t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=MASK
// CHECK: jq.capabilities =
// CHECK-SAME: mma_mask
// CHECK-SAME: lease_target
// OLD: schedule v2 schema: unknown schema value
// POOL: runtime.phi
// COUNT: runtime.tables.strategy: missing coverage
// MASK: runtime.ablation.capability_masks: missing complete chain group
