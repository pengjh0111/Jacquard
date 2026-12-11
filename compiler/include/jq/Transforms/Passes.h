#ifndef JQ_TRANSFORMS_PASSES_H
#define JQ_TRANSFORMS_PASSES_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace jq {
#define GEN_PASS_DECL
#include "jq/Transforms/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "jq/Transforms/Passes.h.inc"
} // namespace jq

#endif
