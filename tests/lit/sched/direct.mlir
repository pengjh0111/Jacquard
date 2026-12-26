// RUN: echo '{"compile":{"dispatch":"direct"}}' >%t.json
// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" --jq-tile-to-warp --jq-warp-workers --jq-warp-to-sched | jq-opt | FileCheck %s
// CHECK: execplan.kernel
// CHECK-SAME: dispatch = #execplan<dispatch direct>
// RUN: echo '{"compile":{"dispatch":"direct"},"runtime":{"ablation":{"migrate":true}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=MOVE
// MOVE: compile.dispatch=direct: requires runtime.ablation migrate=false
// RUN: echo '{"compile":{"dispatch":"direct"},"runtime":{"phi":1}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=PHI
// PHI: compile.dispatch=direct: requires runtime.phi=0
// RUN: echo '{"schema":4}' > %t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=OLD
// OLD: schedule v7 schema: unknown schema value, expected version 7
// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-capabilities --jq-tile-to-warp --jq-warp-workers --jq-warp-to-sched | FileCheck %s
// RUN: echo '{"compile":{"dispatch":"queue"}}' >%t.json
// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" --jq-tile-to-warp --jq-warp-workers --jq-warp-to-sched | FileCheck %s --check-prefix=QUEUE
// QUEUE: dispatch = #execplan<dispatch queue>
