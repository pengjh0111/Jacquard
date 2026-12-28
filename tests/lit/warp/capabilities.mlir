// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-events | sed '/tileview.combine/r %inputs/capabilities.inc' > %t
// RUN: jq-opt %t > %t.a
// RUN: jq-opt %t.a > %t.b
// RUN: diff %t.a %t.b
// RUN: FileCheck %s < %t.b
// CHECK: warp.config @layer warps(12)
// CHECK: warp.worktype @load combine warp
// CHECK: warp.worktype @mat chain warpgroup
// CHECK: warp.worktype @pick control warp
// CHECK: warp.mode @stream caps [88, 208, 208]
// CHECK: warp.pool bytes 8192 slots 8
// CHECK: warp.lease_line @shared w13 static
// CHECK: warp.lease_line @down w2 after [@up]
// CHECK: warp.static_lease @shared placement
// CHECK: warp.controller count 1 table 0 phi 1024

// RUN: sed 's/88, 208, 208/128, 208, 208/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=POOL
// POOL: 'warp.mode' op register allocation 69632 exceeds pool 65536
// RUN: sed 's/88, 208, 208/89, 208, 208/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=CAP
// CAP: 'warp.mode' op illegal setmaxnreg value 89
// RUN: sed 's/regs 144/regs 216/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=FIT
// FIT: 'warp.mode' op @mat needs 216 registers, cap 208
// RUN: sed 's/@load, @pick/@load/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=REACH
// REACH: 'warp.worktype' op no capable executor for @pick
// RUN: sed 's/activation 49152/activation 196608/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=SMEM
// SMEM: 'warp.mode' op smem bytes 244736 exceed 232448
// RUN: sed 's/up w13 after \[@shared\]/up w13 after [@down]/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=CYCLE
// CYCLE: 'warp.lease_line' op dependency must have a smaller key: @down
// RUN: sed 's/w2 after \[@up\]/w2 after []/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=UP
// UP: 'warp.lease_line' op missing w13 dependency for @down
// RUN: sed 's/static_lease @shared/static_lease @up/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=STATIC
// STATIC: 'warp.static_lease' op expected a static line, got @up
// RUN: sed 's/reserve 2, 16384/reserve 5, 16384/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=SLOTS
// SLOTS: 'warp.mode' op P6 requires chain capacity and one extra page, got slots and activation reserve 5, 16384
// RUN: sed 's/reserve 2, 16384/reserve 2, 49152/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=ACT
// ACT: 'warp.mode' op P6 requires chain capacity and one extra page, got slots and activation reserve 2, 49152
// RUN: sed 's/controller count 1/controller count 0/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=PHI
// PHI: 'warp.controller' op invalid controller count, table or Q16 phi: 0, 0, 1024
// RUN: sed 's/88, 208, 208/96, 208, 208/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=QUANTA
// QUANTA: 'warp.mode' op register allocation 65536 exceeds launch allocation 64512
// RUN: sed 's/chain warpgroup/chain warp/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=EXEC
// EXEC: 'warp.worktype' op invalid executor warp for chain
// RUN: sed 's/chain warpgroup/chain pair/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=PAIR
// PAIR: shape requires matching collective and pair self supply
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
