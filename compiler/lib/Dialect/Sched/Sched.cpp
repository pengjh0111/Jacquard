#include "jq/Dialect/Sched/Sched.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;

#include "jq/Dialect/Sched/SchedDialect.cpp.inc"
#include "jq/Dialect/Sched/SchedEnums.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "jq/Dialect/Sched/SchedAttrs.cpp.inc"
#define GET_OP_CLASSES
#include "jq/Dialect/Sched/SchedOps.cpp.inc"

namespace jq::sched {
void JqSchedDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "jq/Dialect/Sched/SchedAttrs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "jq/Dialect/Sched/SchedOps.cpp.inc"
      >();
}

LogicalResult Kernel::verify() {
  if (getGrid() < 1 || getThreads() < 1 || getSmemBytes() < 1 || getBuckets().empty())
    return emitOpError("invalid launch configuration");
  Block &body = getBody().front();
  if (!llvm::hasSingleElement(body.getOps<Plan>()) ||
      !llvm::hasSingleElement(body.getOps<Events>()) ||
      !llvm::hasSingleElement(body.getOps<Workspace>()) ||
      !llvm::hasSingleElement(body.getOps<Smem>()))
    return emitOpError("expected one plan, event layout, workspace layout, and smem layout");
  return success();
}
} // namespace jq::sched
