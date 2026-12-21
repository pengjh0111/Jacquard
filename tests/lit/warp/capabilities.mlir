// RUN: jq-opt %inputs/internal.mlir %program | sed '/jq_tile.combine/r %inputs/capabilities.inc' > %t
// RUN: jq-opt %t > %t.a
// RUN: jq-opt %t.a > %t.b
// RUN: diff %t.a %t.b
// RUN: FileCheck %s < %t.b
// CHECK: jq_warp.config @layer warps(12)
// CHECK: jq_warp.worktype @load combine warp
// CHECK: jq_warp.worktype @mat chain warpgroup
// CHECK: jq_warp.worktype @pick control warp
// CHECK: jq_warp.mode @stream caps [88, 208, 208]
// CHECK: jq_warp.pool bytes 8192 slots 8
// CHECK: jq_warp.lease_line @shared w13 static
// CHECK: jq_warp.lease_line @down w2 after [@up]
// CHECK: jq_warp.static_lease @shared placement
// CHECK: jq_warp.controller count 1 table 0 phi 1024

// RUN: sed 's/88, 208, 208/128, 208, 208/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=POOL
// POOL: 'jq_warp.mode' op register allocation 69632 exceeds pool 65536
// RUN: sed 's/88, 208, 208/89, 208, 208/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=CAP
// CAP: 'jq_warp.mode' op illegal setmaxnreg value 89
// RUN: sed 's/regs 144/regs 216/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=FIT
// FIT: 'jq_warp.mode' op @mat needs 216 registers, cap 208
// RUN: sed 's/@load, @pick/@load/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=REACH
// REACH: 'jq_warp.worktype' op no capable executor for @pick
// RUN: sed 's/activation 49152/activation 196608/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=SMEM
// SMEM: 'jq_warp.mode' op smem bytes 244736 exceed 232448
// RUN: sed 's/up w13 after \[@shared\]/up w13 after [@down]/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=CYCLE
// CYCLE: 'jq_warp.lease_line' op dependency must have a smaller key: @down
// RUN: sed 's/w2 after \[@up\]/w2 after []/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=UP
// UP: 'jq_warp.lease_line' op missing w13 dependency for @down
// RUN: sed 's/static_lease @shared/static_lease @up/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=STATIC
// STATIC: 'jq_warp.static_lease' op expected a static line, got @up
// RUN: sed 's/reserve 2, 16384/reserve 5, 16384/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=SLOTS
// SLOTS: 'jq_warp.mode' op P6 requires chain capacity and one extra page, got slots and activation reserve 5, 16384
// RUN: sed 's/reserve 2, 16384/reserve 2, 49152/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=ACT
// ACT: 'jq_warp.mode' op P6 requires chain capacity and one extra page, got slots and activation reserve 2, 49152
// RUN: sed 's/controller count 1/controller count 0/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=PHI
// PHI: 'jq_warp.controller' op invalid controller count, table or Q16 phi: 0, 0, 1024
// RUN: sed 's/88, 208, 208/96, 208, 208/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=QUANTA
// QUANTA: 'jq_warp.mode' op register allocation 65536 exceeds launch allocation 64512
// RUN: sed 's/chain warpgroup/chain warp/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=EXEC
// EXEC: 'jq_warp.worktype' op invalid executor warp for chain
// RUN: sed 's/chain warpgroup/chain pair/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=PAIR
// PAIR: 'jq_warp.mode' op paired chain requires two identical members for @mat
// RUN: sed 's/full 33/full 32/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=FULL
// FULL: incorrect full or empty participation budget
// RUN: sed 's/phase 0/phase 1/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=WRAP
// WRAP: invalid initial phase or window depth
// RUN: sed 's/drain \[@mat\]/drain []/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=DRAIN
// DRAIN: missing consumer or tile extent
// RUN: sed 's/rows \[64\]/rows [63]/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=BYTES
// BYTES: incorrect transaction extent for @mat
// RUN: sed 's/drain \[@mat\] rows \[64\] tokens \[64\]/drain [@mat, @mat] rows [64, 64] tokens [64, 64]/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=DOUBLE
// DOUBLE: invalid consumer or duplicate release @mat
// RUN: sed 's/page_k \[64, 64\]/page_k [32, 64]/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=RANGE
// RANGE: expected two positive panel-aligned K ranges
