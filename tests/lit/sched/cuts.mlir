// RUN: sed -e 's/receive_slots: 0/receive_slots: 1/' -e 's/widths: auto/widths: [8, 16, 32, 64]/' -e 's/page_k: \[64, 128, 256\]/page_k: [64]/' -e 's/  depth: 0/  depth: 2/' -e 's/sigma_cluster: 1/sigma_cluster: 0.25/' -e 's/pages: 0, ring: false/pages: 1, ring: true/' -e 's/order: spatial/order: temporal/' %jq_policy > %t.cfg
// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%t.cfg ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp --jq-warp-roles --jq-warp-to-sched > %t
// RUN: jq-opt %t | FileCheck %s
// RUN: sed 's/prefix_table = array<i64: 0,/prefix_table = array<i64: -1,/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=TABLE
// RUN: sed 's/cut page step/cut row_tile step/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=CUT
// RUN: sed 's/move scope cluster/move scope wg/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=SCOPE
// RUN: sed 's/partials \[\([0-9]*\)\] f32/partials [\1] f16/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=PART
// RUN: sed 's/line, 1, 256, 1, page/static, 1, 256, 1, page/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=PAIR
// CHECK: sigma_cluster = 16384
// CHECK-SAME: temporal = true
// CHECK: drop scope wg
// CHECK: move scope cta
// CHECK: move scope cluster
// CHECK: move scope gpu
// CHECK: cut page step
// CHECK: jq_tile.buffer @fragments partials
// CHECK: prefix_table = array<i64: 0, 1, 2
// TABLE: invalid prefix assignment
// CUT: line cut disagrees
// SCOPE: transfer requires compute
// PART: expected flat static f32
// PAIR: page cuts require a routed line
// RUN: sed 's/, prefixes = \[[^]]*\]//' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=AXES
// AXES: decomposition axes inconsistent
// RUN: sed 's/sigma_cta: 1/sigma_cta: -0.1/' %jq_policy > %t.bad
// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%t.bad ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-decompose --jq-choose-schedule 2>&1 | FileCheck %s --check-prefix=SIGMA
// SIGMA: fixup: sigma_cta: expected threshold in [0,1]
// RUN: sed 's/receive_slots: 1/receive_slots: 0/' %t.cfg > %t.missing
// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%t.missing ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp 2>&1 | FileCheck %s --check-prefix=SLOTS
// SLOTS: cuts.receive_slots: local or cluster transfers require one receive slot per group
// RUN: sed 's/widths: \[8, 16, 32, 64\]/widths: [8, 256]/' %t.cfg > %t.wide
// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%t.wide ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-decompose --jq-choose-schedule --jq-tile-to-warp 2>&1 | FileCheck %s --check-prefix=SPACE
// SPACE: prefix.form: combined optional storage requires
