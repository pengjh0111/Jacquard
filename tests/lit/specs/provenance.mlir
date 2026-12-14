// RUN: sed '/^  mma.n.step:/d' %jq_targets/sm90a.yaml >%t.missing
// RUN: not jq-opt %s --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%t.missing device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: sed '/^  mma.m:/s/documented/unverified/' %jq_targets/sm90a.yaml >%t.unknown
// RUN: not jq-opt %s --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%t.unknown device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: sed '/^  copy.tma:/s/documented/verified/' %jq_targets/sm90a.yaml >%t.wrong
// RUN: not jq-opt %s --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%t.wrong device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" 2>&1 | FileCheck %s --check-prefix=WRONG
// MISSING: provenance: mma.n.step: missing required key
// UNKNOWN: mma.m: required capability is unverified
// WRONG: provenance: copy.tma: source: verified capability requires repository evidence
module {}
