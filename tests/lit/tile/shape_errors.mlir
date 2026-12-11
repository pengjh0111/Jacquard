// RUN: sed 's/2048/2047/g' %inputs/internal.mlir > %t
// RUN: not jq-opt %t --jq-attach-specs="target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile 2>&1 | FileCheck %s

// CHECK: hidden=2047 must be divisible by BK=64
