// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-to-warp > %t.good
// RUN: sed 's/warps(1, 2)/warps(0, 2)/' %t.good | not jq-opt 2>&1 | FileCheck %s --check-prefix=GAP
// RUN: sed 's/warps(3, 4)/warps(3, 5)/;s/warps(4, 12)/warps(5, 12)/' %t.good | not jq-opt 2>&1 | FileCheck %s --check-prefix=ALIGN
// RUN: sed 's/arrivals(10)/arrivals(9)/' %t.good | not jq-opt 2>&1 | FileCheck %s --check-prefix=ARRIVE
// GAP: invalid warp interval
// ALIGN: compute requires whole aligned warpgroups
// ARRIVE: expected arrivals 10, got 9
// RUN: jq-opt --verify-diagnostics %s

// expected-error @+1 {{'jq_warp.channel' op invalid channel capacity or arrivals}}
jq_warp.channel @bad fill(st_shared) stages(0) slot_bytes(64) producer(@controller) consumers [@compute] arrivals(1)
