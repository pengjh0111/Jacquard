// RUN: sed 's/"BM":\[64,128,192,256\]/"BM":[256]/' %jq_ops > %t.json
// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%t.json" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-to-warp 2>&1 | FileCheck %s --check-prefix=REJECT
// RUN: %python -c 'import json,sys; d=json.load(open(sys.argv[1])); x=next(x for x in d["ops"] if x["name"]=="tma_load_tile"); d["ops"].append(dict(x,name="tma_load_tile_hi",priority=1)); print(json.dumps(d))' %jq_ops > %t.json
// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%t.json" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-events --jq-tile-to-warp | FileCheck %s --check-prefix=HIGH

// REJECT: no registered op for jq_tile.load_w (T=bf16): tma_load_tile: BM=128 not in [256]
// HIGH: jq_warp.call @tma_load_tile_hi
