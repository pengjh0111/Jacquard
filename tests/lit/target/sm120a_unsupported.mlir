// RUN: not env JQ_DEBUG=1 jq-opt %inputs/internal.mlir --jq-attach-specs="probes=%probes calibration=%cost_cc120_test target=%jq_targets/sm120a.yaml device=%inputs/device_cc120_test.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-decompose --jq-choose-capabilities --jq-tile-to-warp 2>&1 | FileCheck %s

// CHECK: excluded cluster channel: cluster, DSMEM, remote_arrive or st_async unavailable or unverified
// CHECK: missing WGMMA, target mma.family=warp_sync
// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="probes=%probes calibration=%cost_cc120_test target=%jq_targets/sm120a.yaml device=%inputs/device_cc120_test.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-decompose | FileCheck %s --check-prefix=MENU
// MENU: channels = [#tileview.transfer<cta>, #tileview.transfer<global>]
// MENU-NOT: #tileview.transfer<cluster>
// MENU-NOT: multicast
