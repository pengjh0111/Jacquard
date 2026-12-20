// RUN: jq-opt %inputs/internal.mlir %program >%t
// RUN: sed 's/input abi(x)/unknown abi(x)/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=ENUM
// RUN: sed 's/ input abi(x)/ input/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=INPUT
// RUN: sed 's/@slots slots /@slots slots abi(x) /; s/@x input abi(x)/@x h/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=SLOTS
// RUN: sed 's/abi(out)/abi(x)/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=ABI
// RUN: sed 's/weight \[128, 2048\]/weight [tokens, 2048]/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=WEIGHT
// RUN: sed 's/Bmax = 256/Bmax = 255/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=BUCKET
// RUN: sed '/@slots slots /s/bf16/f32/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=DTYPE
// DTYPE: expected slots with output dtype 'bf16'
// ENUM: expected
// INPUT: abi required exactly for input or output
// SLOTS: abi required exactly for input or output
// ABI: duplicate ABI binding x
// WEIGHT: invalid dimension for weight
// BUCKET: expected increasing positive buckets
