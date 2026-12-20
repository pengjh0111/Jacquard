// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="probes=%probes target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-decompose --jq-choose-capabilities 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="probes=%probes target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops calibration=%inputs/calibration_synthetic.json" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-decompose --jq-choose-capabilities | FileCheck %s
// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="probes=%probes target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_4sm.json policy=%jq_policy ops=%jq_ops calibration=%inputs/calibration_synthetic.json" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-decompose --jq-choose-capabilities 2>&1 | FileCheck %s --check-prefix=DEVICE
// RUN: sed 's/"step"/"other"/' %inputs/calibration_synthetic.json >%t.groups
// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="probes=%probes target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops calibration=%t.groups" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-decompose --jq-choose-capabilities 2>&1 | FileCheck %s --check-prefix=GROUPS
// RUN: sed 's/"schema": 5/"schema": 1/' %inputs/calibration_synthetic.json >%t.version
// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="probes=%probes target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops calibration=%t.version" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-decompose --jq-choose-capabilities 2>&1 | FileCheck %s --check-prefix=VERSION
// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="probes=%probes target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops calibration=%t.missing" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-decompose --jq-choose-capabilities 2>&1 | FileCheck %s --check-prefix=MISSING
// CHECK: jq.capabilities =
// DEVICE: device.key synthetic-cc90-sm132-mem1000 does not match synthetic-cc90-sm4-mem1000
// GROUPS: missing group step. Run PYTHONPATH=bench python -m jqcalibrate
// VERSION: expected schema 5
// MISSING: unavailable for synthetic-cc90-sm132-mem1000. Run PYTHONPATH=bench python -m jqcalibrate
// RUN: sed 's/"pickup":/"other":/' %inputs/calibration_synthetic.json >%t.keys
// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="probes=%probes target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops calibration=%t.keys" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-decompose --jq-choose-capabilities 2>&1 | FileCheck %s --check-prefix=KEYS
// KEYS: cost model: missing feed.pickup
module {}
