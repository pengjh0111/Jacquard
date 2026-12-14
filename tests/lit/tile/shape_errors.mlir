// RUN: sed 's/2048/2047/g' %inputs/internal.mlir > %t
// RUN: not jq-opt %t --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile 2>&1 | FileCheck %s --check-prefix=HIDDEN

// HIDDEN: hidden=2047 must be divisible by BK=64

// RUN: sed 's/1536/1538/g; s/768/769/g' %inputs/internal.mlir > %t.intermediate
// RUN: not jq-opt %t.intermediate --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile 2>&1 | FileCheck %s --check-prefix=INTER
// INTER: intermediate=769 must be divisible by BK=64

// RUN: sed 's/1024x1024xbf16/1026x1024xbf16/g; s/1024x512xbf16/1024x513xbf16/g' %inputs/external.mlir > %t.shared
// RUN: not jq-opt %t.shared --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile 2>&1 | FileCheck %s --check-prefix=SHARED
// SHARED: shared.intermediate=513 must be divisible by BK=64

// RUN: sed 's/chain_max: 256/chain_max: 4/' %jq_policy > %t.missing
// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%t.missing ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile 2>&1 | FileCheck %s --check-prefix=MISSING
// MISSING: jq-graph-to-tile: no tokens.templates entry <= min(chain_max=4, N_reg=256)

// RUN: sed 's/chain_max: 256/chain_max: 24/' %jq_policy > %t.fit
// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%t.fit ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile 2>&1 | FileCheck %s --check-prefix=FIT
// FIT: Nmax = 16

// RUN: sed 's/templates: \[8,/templates: [9,/' %jq_policy > %t.invalid
// RUN: not jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%t.invalid ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile 2>&1 | FileCheck %s --check-prefix=INVALID
// INVALID: tokens.templates entry 9 is outside target mma.n [8, 256] step 8
