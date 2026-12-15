// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp > %t
// RUN: sed 's/weight warps(1, 2)/weight warps(2, 3)/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=GAP
// RUN: sed 's/compute warps(4, 12)/compute warps(4, 11)/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=ALIGN
// RUN: sed 's/weight warps(1, 2)/control warps(1, 2)/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=ROLE
// RUN: sed 's/@load code 0/@load code 1/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=CODE
// RUN: sed 's/regs(184)/regs(248)/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=BUDGET
// GAP: invalid warp interval
// ALIGN: compute requires whole aligned warpgroups
// ROLE: duplicate role kind
// CODE: duplicate opcode number
// BUDGET: invalid configuration
