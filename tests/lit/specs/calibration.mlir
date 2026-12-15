// RUN: not jq-opt %s --jq-attach-specs="target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: jq-opt %s --jq-attach-specs="target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops calibration=%inputs/calibration_synthetic.json" | FileCheck %s
// RUN: not jq-opt %s --jq-attach-specs="target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_4sm.json policy=%jq_policy ops=%jq_ops calibration=%inputs/calibration_synthetic.json" 2>&1 | FileCheck %s --check-prefix=DEVICE
// RUN: sed 's/"step"/"other"/' %inputs/calibration_synthetic.json >%t.groups
// RUN: not jq-opt %s --jq-attach-specs="target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops calibration=%t.groups" 2>&1 | FileCheck %s --check-prefix=GROUPS
// RUN: sed 's/"schema": 2/"schema": 1/' %inputs/calibration_synthetic.json >%t.version
// RUN: not jq-opt %s --jq-attach-specs="target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops calibration=%t.version" 2>&1 | FileCheck %s --check-prefix=VERSION
// RUN: not jq-opt %s --jq-attach-specs="target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops calibration=%t.missing" 2>&1 | FileCheck %s --check-prefix=MISSING
// CHECK: jq.calibration =
// DEVICE: device.key synthetic-cc90-sm132-mem1000 does not match synthetic-cc90-sm4-mem1000
// GROUPS: missing group step. Run PYTHONPATH=bench python -m jqcalibrate
// VERSION: expected schema 2
// MISSING: unavailable for synthetic-cc90-sm132-mem1000. Run PYTHONPATH=bench python -m jqcalibrate
module {}
