// RUN: sed 's/warp\.fill\.weight/jq_warp.fill.weight/g' %jq_ops > %t.json
// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="probes=%probes calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%t.json" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-decompose --jq-choose-capabilities --jq-tile-to-warp 2>&1 | FileCheck %s --check-prefix=LEGACY
// RUN: sed 's/"Rows":\[64,128\]/"Rows":[256]/' %jq_ops > %t.json
// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="probes=%probes calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%t.json" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-decompose --jq-choose-capabilities --jq-tile-to-warp 2>&1 | FileCheck %s --check-prefix=REJECT
// RUN: %python -c 'import json,sys; d=json.load(open(sys.argv[1])); x=next(x for x in d["ops"] if x["name"]=="tma_page"); d["ops"].append(dict(x,name="tma_page_hi",priority=1)); print(json.dumps(d))' %jq_ops > %t.json
// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="probes=%probes calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%t.json" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-decompose --jq-choose-capabilities --jq-tile-to-warp | FileCheck %s --check-prefix=HIGH

// REJECT: no registered op for warp.fill.weight: tma_page: Rows=64 not in [256]
// HIGH: warp.worktype {{.*}} weight_impl = @tma_page_hi
// LEGACY: no registered op for warp.fill.weight: no implementation
