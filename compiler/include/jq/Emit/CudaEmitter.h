#pragma once
#include "jq/Dialect/Sched/Sched.h"
namespace jq {
mlir::LogicalResult emitCuda(heddle::execplan::Plan plan, llvm::raw_ostream &os);
}
