// The large cc90 occupancy fixture uses M2 K1. Clock fields are synthetic.
// RUN: sed 's/"8": 15/"8": 17/' %inputs/device_cc90_132sm.json >%t.grid
// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="probes=%probes calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%t.grid policy=%jq_policy ops=%jq_ops" 2>&1 | FileCheck %s --check-prefix=GRID
// RUN: sed 's/232448/232449/' %inputs/device_cc90_132sm.json >%t.smem
// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="probes=%probes calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%t.smem policy=%jq_policy ops=%jq_ops" 2>&1 | FileCheck %s --check-prefix=SMEM
// GRID: invalid max_active_clusters[8]=17
// SMEM: smem_per_block_optin=232449 exceeds target limit 232448
// RUN: split-file %s %t
// RUN: jq-opt %t/input.mlir --jq-attach-specs="probes=%probes calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%t/empty-ops.json" | FileCheck %s --check-prefix=OK
// RUN: not jq-opt %t/input.mlir --jq-attach-specs="probes=%probes calibration=%inputs/calibration_synthetic.json target=%t/missing.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%t/empty-ops.json" 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: not jq-opt %t/input.mlir --jq-attach-specs="probes=%probes calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%t/negative.json policy=%jq_policy ops=%t/empty-ops.json" 2>&1 | FileCheck %s --check-prefix=NEG
// RUN: not jq-opt %t/input.mlir --jq-attach-specs="probes=%probes calibration=%cost_cc120_test target=%jq_targets/sm90a.yaml device=%inputs/device_cc120_test.json policy=%jq_policy ops=%t/empty-ops.json" 2>&1 | FileCheck %s --check-prefix=CC
// RUN: not jq-opt %t/input.mlir --jq-attach-specs="probes=%probes calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%t/regs.json policy=%jq_policy ops=%t/empty-ops.json" 2>&1 | FileCheck %s --check-prefix=REGS
// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="probes=%probes calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%t/policy.yaml ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile --jq-tile-decompose --jq-choose-capabilities 2>&1 | FileCheck %s --check-prefix=POLICY

// RUN: sed 's/n: {min: 8/n: {min: 0/' %jq_targets/sm90a.yaml > %t/invalid-target.yaml
// RUN: not jq-opt %t/input.mlir --jq-attach-specs="probes=%probes calibration=%inputs/calibration_synthetic.json target=%t/invalid-target.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%t/empty-ops.json" 2>&1 | FileCheck %s --check-prefix=TARGET

// OK: module attributes {jq.calibration_path = {{.*}}jq.device = {{.*}}jq.ops = [], jq.policy = {{.*}}jq.target =
// MISSING: jq-attach-specs: {{.*}}missing.yaml: nvcc_arch: missing required key
// NEG: jq-attach-specs: {{.*}}negative.json: num_sms: expected integer >= 1, got -1
// CC: jq-attach-specs: {{.*}}device_cc120_test.json: compute_capability=[12, 0] does not match target [9, 0]
// REGS: jq-attach-specs: {{.*}}regs.json: regs_per_sm=32768 does not match target regs.file_per_sm=65536
// TARGET: jq-attach-specs: {{.*}}invalid-target.yaml: mma: n: min: expected integer >= 1, got 0
// POLICY: jq-choose-capabilities: missing policy.capabilities

//--- input.mlir
module {}
//--- empty-ops.json
{"ops": []}
//--- missing.yaml
name: missing_nvcc_arch
//--- negative.json
{"compute_capability": [9, 0], "num_sms": -1, "smem_per_block_optin": 232448,
 "l2_bytes": 1, "regs_per_sm": 65536}
//--- regs.json
{"compute_capability": [9, 0], "num_sms": 4, "smem_per_block_optin": 232448,
 "l2_bytes": 1, "regs_per_sm": 32768, "name":"Synthetic", "sm_clock_khz":2000000,
 "mem_clock_khz":1000000, "driver_version":"synthetic", "cooperative_launch":true,
 "max_active_clusters":{"1":4}}
//--- policy.yaml
router: {max_splits: wide}
prologue: {router: {form: auto, splits: 0}}
