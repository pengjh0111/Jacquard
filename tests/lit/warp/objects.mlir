// RUN: jq-opt %inputs/internal.mlir %program | sed '/jq_tile.combine/r %inputs/objects.inc' > %t
// RUN: jq-opt %t | jq-opt | FileCheck %s
// RUN: sed 's/consumers 1/consumers 3/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=RING
// RUN: sed 's/command group 0 capacity 32/command group 0 capacity 0/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=QUEUE
// RUN: sed 's/impl @mma_step/impl @absent/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=OP
// RUN: sed 's/interpreter = \[@step/interpreter = [@fetch/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=ROLE
// RUN: sed 's/step @step/step @store/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=LINE
// RUN: sed 's/commands \[@fetch/commands [@bogus/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=STATIC
// RUN: sed 's/step scope wg/step scope gpu/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=SCOPE
// RUN: sed 's/static_program @router/static_program @unknown/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=SOURCE
// SCOPE: scope does not match object operation
// SOURCE: invalid static program source
// CHECK: jq_warp.ring @weights weight group 0 slots 2 bytes 8192 consumers 1 scope cta
// CHECK: jq_warp.queue @fills fill group 0 capacity 32 ring @weights
// CHECK: jq_warp.opcode @step code 0 @math step scope wg impl @mma_step
// CHECK: jq_warp.line @work contract @down rows 64 pages 12 page_k 64 cut row_tile
// CHECK: jq_warp.static_program @router commands [@fetch, @step]
// RING: invalid CTA ring capacity
// QUEUE: invalid CTA queue capacity
// OP: unknown registry implementation @absent
// ROLE: foreign opcode @fetch
// LINE: invalid contract, geometry or line operations
// STATIC: unknown static opcode @bogus
