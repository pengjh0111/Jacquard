// RUN: echo '{"runtime":{"worker":{"poll":0}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=POLL
// POLL: runtime.worker.poll
// RUN: echo '{"runtime":{"prefetch":{"w2_pages":-1}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=FUTURE
// FUTURE: runtime.prefetch.w2_pages
// RUN: echo '{"runtime":{"control":{"alpha":0}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=ALPHA
// ALPHA: runtime.control.alpha
// RUN: echo '{"runtime":{"control":{"move_limit":-1}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=MOVES
// MOVES: runtime.control.move_limit
// RUN: echo '{"runtime":{"control":{"initial_rate":0}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=RATE
// RATE: runtime.control.initial_rate
// RUN: echo '{"runtime":{"tables":{"lease_target":[{"cost":1,"end":1}]}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=TARGET
// TARGET: runtime.tables.lease_target: missing coverage
// RUN: echo '{"runtime":{"tables":{"sigma":65537}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=SNAP
// SNAP: runtime.tables.sigma
// RUN: echo '{"runtime":{"tables":{"strategy":[{"end":256,"kind":"stream","width":64,"token_rows":128,"S":1,"outer_width":8,"resident_width":8}]}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=TOKEN
// TOKEN: runtime.tables.strategy
// RUN: echo '{"runtime":{"tables":{"strategy":[{"end":256,"kind":"stream","width":8,"sharing":"weight","S":1,"outer_width":8,"resident_width":8}]}}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=SHARING
// SHARING: runtime.tables.strategy
// RUN: echo '{"runtime":{"mode_lookahead":0}}' >%t.json
// RUN: not jq-opt %inputs/internal.mlir %program --jq-tile-decompose --jq-choose-capabilities="schedule=%t.json" 2>&1 | FileCheck %s --check-prefix=LOOKAHEAD
// LOOKAHEAD: runtime.mode_lookahead
