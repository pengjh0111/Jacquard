// RUN: %layer bf16 1 > %t.bf16
// RUN: jq-opt %t.bf16 --jq-attach-specs="gpu=%jq_targets/gpu/sm100.yaml sms=13" %tile \
// RUN:   --jq-tile-to-warp --jq-check-schedule=ops=%jq_ops --jq-warp-to-sched | jq-opt | FileCheck \
// RUN:   %s --check-prefix=DEFAULT
// DEFAULT: warp.role @compute warps(1)
// DEFAULT: warp.do [@compute] [@fc1::@mma, @fc2::@mma]
// DEFAULT: verified

// RUN: not jq-opt %t.bf16 --jq-attach-specs="gpu=%jq_targets/gpu/sm90.yaml sms=13" %tile \
// RUN:   --jq-tile-to-warp=schedule=%inputs/separate.mlir --jq-check-schedule=ops=%jq_ops 2>&1 | \
// RUN:   FileCheck %s --check-prefix=REG
// REG: error: R2 @fc1::@finish needs accumulator from [@issue]
// RUN: jq-opt %t.bf16 --jq-attach-specs="gpu=%jq_targets/gpu/sm100.yaml sms=13" %tile \
// RUN:   --jq-tile-to-warp=schedule=%inputs/separate.mlir --jq-check-schedule=ops=%jq_ops | \
// RUN:   FileCheck %s --check-prefix=TMEM
// TMEM: warp.do [@issue] [@fc1::@mma, @fc2::@mma]
// TMEM: warp.do [@store] [@fc1::@finish, @fc2::@finish]
// TMEM: verified

// RUN: sed -e 's/threads(384)/threads(352)/' -e 's/@issue warps(4)/@issue warps(3)/' \
// RUN:   %inputs/separate.mlir > %t.short
// RUN: not jq-opt %t.bf16 --jq-attach-specs="gpu=%jq_targets/gpu/sm90.yaml sms=13" %tile \
// RUN:   --jq-tile-to-warp=schedule=%t.short --jq-check-schedule=ops=%jq_ops 2>&1 | FileCheck %s \
// RUN:   --check-prefix=R1
// R1: error: R1 @fc1::@mma needs aligned groups of 4 warps, @issue has 3

// RUN: sed 's/regs(72)/regs(88)/' %inputs/separate.mlir > %t.over
// RUN: not jq-opt %t.bf16 --jq-attach-specs="gpu=%jq_targets/gpu/sm90.yaml sms=13" %tile \
// RUN:   --jq-tile-to-warp=schedule=%t.over --jq-check-schedule=ops=%jq_ops 2>&1 | FileCheck %s \
// RUN:   --check-prefix=R3
// R3: error: R3 @separate needs
// R3-SAME: 66560 steady registers, available 65536
