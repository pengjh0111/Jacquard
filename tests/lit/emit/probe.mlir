// RUN: echo '[{"token":true,"s":1,"cap":192,"n":128,"launch":168,"threads":384,"kind":"chain","share":"none"}]' >%t
// RUN: jq-compile --probe-kernels %t | FileCheck %s
// RUN: echo '[{"token":true,"s":2,"cap":192,"n":128,"launch":168,"threads":384,"kind":"chain","share":"none"}]' >%t
// RUN: not jq-compile --probe-kernels %t 2>&1 | FileCheck %s --check-prefix=INVALID
// CHECK: #include "jq/l2/ctrl/region.cuh"
// CHECK: candidate_0(const __grid_constant__ Trial p)
// CHECK: trial<128,1,1,192,168,WorkKind::chain,jq::l2::mma::Share::none>
// INVALID: invalid probe shape at 0
