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
  auto tables = body.getOps<Table>();
  if (!tables.empty()) {
    auto plans = body.getOps<Planning>();
    if (!llvm::hasSingleElement(tables) || !llvm::hasSingleElement(plans))
      return emitOpError("expected one static table and planning record");
    auto table = *tables.begin();
    auto offsets = table.getOffsets();
    if (offsets.size() != getGrid() + 1 || offsets.front() != 0 || !llvm::is_sorted(offsets) ||
        offsets.back() * 15 != int64_t(table.getCommands().size()))
      return emitOpError("invalid static command offsets or record size");
    auto plan = *plans.begin();
    if (!plan.getVariants() || llvm::any_of(plan.getSelectOwners(), [&](int64_t rank) {
          return rank < 0 || rank >= int64_t(getGrid());
        }))
      return emitOpError("invalid planning variants or select owner");
  } else if (!llvm::hasSingleElement(body.getOps<Plan>()))
    return emitOpError("missing plan");
  if (!llvm::hasSingleElement(body.getOps<Events>()) ||
      !llvm::hasSingleElement(body.getOps<Workspace>()) ||
      !llvm::hasSingleElement(body.getOps<Smem>()))
    return emitOpError("expected one plan, event layout, workspace layout, and smem layout");
  return success();
}
} // namespace jq::sched
