#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/Derived.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

using namespace mlir;

#include "jq/Dialect/Warp/WarpDialect.cpp.inc"
#define GET_OP_CLASSES
#include "jq/Dialect/Warp/WarpOps.cpp.inc"

namespace jq::warp {
void JqWarpDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "jq/Dialect/Warp/WarpOps.cpp.inc"
      >();
}

LogicalResult Config::verify() {
  auto module = (*this)->getParentOfType<ModuleOp>();
  auto target = TargetSpec::read(module->getAttrOfType<DictionaryAttr>("jq.target"), "jq.target");
  if (!target)
    return emitOpError() << llvm::toString(target.takeError());
  int64_t covered = 0, total = 0;
  llvm::SmallVector<int64_t> perWarp;
  for (auto role : getBody().front().getOps<Role>()) {
    auto kind = role.getKind();
    if (kind != "controller" && kind != "memory" && kind != "compute" && kind != "idle")
      return role.emitOpError("invalid role kind: ") << kind;
    if (role.getBegin() != covered || role.getEnd() <= role.getBegin() ||
        role.getEnd() > getWarps())
      return role.emitOpError("invalid warp interval: ")
             << role.getBegin() << ", " << role.getEnd();
    auto regs = static_cast<int64_t>(role.getRegs());
    if (regs < 1 || (target->regs.realloc && !target->regs.realloc->contains(regs)))
      return role.emitOpError("invalid register allocation: ") << regs;
    for (auto warp = role.getBegin(); warp < role.getEnd(); ++warp) {
      if (warp % warpsPerGroup && !perWarp.empty() && regs != perWarp.back())
        return role.emitOpError("warpgroup has inconsistent register allocation: ") << regs;
      perWarp.push_back(regs);
    }
    total += regs * warpSize * (role.getEnd() - role.getBegin());
    covered = role.getEnd();
  }
  if (covered != getWarps() || covered % warpsPerGroup != 0 || total > target->regs.filePerSm)
    return emitOpError("invalid configuration: ") << covered << " warps, " << total << " registers";
  return success();
}

LogicalResult Channel::verify() {
  if (getStages() < 1 || getSlotBytes() < 1 || getArrivals() < 1 || getConsumers().empty())
    return emitOpError("invalid channel capacity or arrivals");
  if (getFill() != "tma" && getFill() != "cp_async" && getFill() != "st_shared")
    return emitOpError("invalid fill: ") << getFill();
  return success();
}
} // namespace jq::warp
