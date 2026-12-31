#include "jq/Dialect/Sched/Sched.h"
#include "mlir/IR/Builders.h"
using namespace mlir;
#include "jq/Dialect/Sched/SchedDialect.cpp.inc"
#define GET_OP_CLASSES
#include "jq/Dialect/Sched/SchedOps.cpp.inc"
namespace heddle::execplan {
void ExecPlanDialect::initialize() {
  addOperations<Plan, Func, Entry, Warps, Loop, Regs, Wait, Signal, Fence, Sync, Zero, Page, Call,
                Init, Invoke, Scalar, Return>();
}
} // namespace heddle::execplan
