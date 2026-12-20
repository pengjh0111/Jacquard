// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="probes=%probes calibration=%cost_cc90_4sm target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_4sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-decompose > %t.internal.tile.mlir
// RUN: jq-opt %t.internal.tile.mlir --jq-choose-capabilities --jq-tile-to-warp --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.internal.a" -o /dev/null
// RUN: jq-opt %t.internal.tile.mlir --jq-test-rename --jq-choose-capabilities --jq-tile-to-warp --jq-test-rename --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.internal.b" -o /dev/null
// RUN: perl -pe 's/QQ(\w+?)QQ/$1/g' %t.internal.b/kernel.cu | diff - %t.internal.a/kernel.cu
// RUN: perl -pe 's/QQ(\w+?)QQ/$1/g' %t.internal.b/manifest.json | diff - %t.internal.a/manifest.json

// RUN: jq-opt %inputs/external.mlir --jq-attach-specs="probes=%probes calibration=%cost_cc90_4sm target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_4sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-decompose > %t.external.tile.mlir
// RUN: jq-opt %t.external.tile.mlir --jq-choose-capabilities --jq-tile-to-warp --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.external.a" -o /dev/null
// RUN: jq-opt %t.external.tile.mlir --jq-test-rename --jq-choose-capabilities --jq-tile-to-warp --jq-test-rename --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.external.b" -o /dev/null
// RUN: perl -pe 's/QQ(\w+?)QQ/$1/g' %t.external.b/kernel.cu | diff - %t.external.a/kernel.cu
// RUN: perl -pe 's/QQ(\w+?)QQ/$1/g' %t.external.b/manifest.json | diff - %t.external.a/manifest.json
// RUN: echo '{"compile":{"prefix":{"pages":1}}}' > %t.prefix
// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="probes=%probes calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-decompose > %t.seed.tile.mlir
// RUN: jq-opt %t.seed.tile.mlir --jq-choose-capabilities="schedule=%t.prefix" --jq-tile-to-warp --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.seed.a" -o /dev/null
// RUN: jq-opt %t.seed.tile.mlir --jq-test-rename --jq-choose-capabilities="schedule=%t.prefix" --jq-tile-to-warp --jq-test-rename --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.seed.b" -o /dev/null
// RUN: perl -pe 's/QQ(\w+?)QQ/$1/g' %t.seed.b/kernel.cu | diff - %t.seed.a/kernel.cu
// RUN: perl -pe 's/QQ(\w+?)QQ/$1/g' %t.seed.b/manifest.json | diff - %t.seed.a/manifest.json
