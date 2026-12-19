#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/Derived.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;

#include "jq/Dialect/Warp/WarpDialect.cpp.inc"
#include "jq/Dialect/Warp/WarpEnums.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "jq/Dialect/Warp/WarpAttrs.cpp.inc"
#define GET_OP_CLASSES
#include "jq/Dialect/Warp/WarpOps.cpp.inc"

namespace jq::warp {
void JqWarpDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "jq/Dialect/Warp/WarpAttrs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "jq/Dialect/Warp/WarpOps.cpp.inc"
      >();
}

LogicalResult Config::verify() {
  if (!getWarpgroupsAttr())
    return emitOpError("missing warpgroups");
  return success();
}
} // namespace jq::warp

namespace jq::warp {
namespace {
template <class Op> Op resolve(Operation *op, StringRef name) {
  return dyn_cast_or_null<Op>(mlir::SymbolTable::lookupSymbolIn(op->getParentOp(), name));
}
LogicalResult registered(Operation *op, StringRef impl) {
  auto module = op->getParentOfType<ModuleOp>();
  auto ops = module->getAttrOfType<ArrayAttr>("jq.ops");
  if (ops)
    for (auto value : ops) {
      auto entry = dyn_cast<DictionaryAttr>(value);
      auto name = entry ? entry.getAs<StringAttr>("name") : StringAttr();
      if (name && name.getValue() == impl)
        return success();
    }
  return op->emitOpError("unknown registry implementation @") << impl;
}
} // namespace

LogicalResult WorkType::verify() {
  if (getRegsAttr().getInt() < 1 || getSmemAttr().getInt() < 0 || getCostIndexAttr().getInt() < 0)
    return emitOpError("invalid registers, scratch bytes or cost index: ")
           << getRegs() << ", " << getSmem() << ", " << getCostIndex();
  bool valid = false;
  switch (getKind()) {
  case WorkKind::chain:
    valid = getExecutor() == Executor::warpgroup;
    break;
  case WorkKind::wload:
    valid = getExecutor() == Executor::thread;
    break;
  case WorkKind::route:
    valid = getExecutor() != Executor::thread;
    break;
  default:
    valid = getExecutor() == Executor::warp;
    break;
  }
  if (!valid)
    return emitOpError("invalid executor ")
           << stringifyExecutor(getExecutor()) << " for " << stringifyWorkKind(getKind());
  return registered(*this, getImpl());
}

LogicalResult LeaseLine::verify() {
  if (getSplitIndexAttr().getInt() < 0 || getSnapIndexAttr().getInt() < 0)
    return emitOpError("invalid split or snap table index: ")
           << getSplitIndex() << ", " << getSnapIndex();
  // Stage and projection strictly order all cross-line edges. Coordinates
  // within the two lines refer to the same expert and token block.
  auto rank = [](LeaseLine line) { return std::pair(!line.getIsStatic(), line.getProjection()); };
  bool up = false;
  for (Attribute value : getAfter()) {
    auto ref = cast<FlatSymbolRefAttr>(value);
    auto before = resolve<LeaseLine>(*this, ref.getValue());
    if (!before || rank(before) >= rank(*this))
      return emitOpError("dependency must have a smaller key: ") << ref;
    up |= before.getIsStatic() == getIsStatic() && before.getProjection() == Projection::w13;
  }
  if (getProjection() == Projection::w2 && !up)
    return emitOpError("missing w13 dependency for @") << getSymName();
  return success();
}

LogicalResult StaticLease::verify() {
  auto line = resolve<LeaseLine>(*this, getSource());
  auto type = resolve<WorkType>(*this, getSource());
  if (!(line && line.getIsStatic()) && !(type && type.getKind() == WorkKind::wload))
    return emitOpError("expected a static line or weight prefetch, got @") << getSource();
  return success();
}

namespace {
LogicalResult verifyModes(Config config, const TargetSpec &target, const DeviceInfo &device,
                          Pool pool) {
  Block &body = config.getBody().front();
  uint64_t groups = config.getWarpgroups().value_or(0);
  if (!groups || groups > target.threadsPerCtaMax / threadsPerGroup ||
      config.getWarps() != groups * warpsPerGroup ||
      config.getThreads() != groups * threadsPerGroup)
    return config.emitOpError("invalid thread geometry for warpgroups ") << groups;
  if (!target.regs.realloc || !target.has({"regs.realloc"}))
    return config.emitOpError("register modes require regs.realloc");
  auto registers = std::min(target.regs.filePerSm, device.regsPerSm);
  auto memory = std::min(target.smemPerCtaMax, device.smemPerBlockOptin);
  if (config.getRegisterPool() != registers || config.getSmemLimit() != memory)
    return config.emitOpError("expected register_pool ")
           << registers << " and smem_limit " << memory;
  if (pool.getSlotBytesAttr().getInt() < 1 || pool.getMaxSlotsAttr().getInt() < 1 ||
      pool.getPageActivationAttr().getInt() < 1 || pool.getFixedBytesAttr().getInt() < 0 ||
      pool.getSlotBytes() > memory || pool.getPageActivation() > memory ||
      pool.getMaxSlots() > memory / pool.getSlotBytes() || pool.getFixedBytes() > memory)
    return pool.emitOpError("invalid slot bytes, slots, activation page or fixed bytes: ")
           << pool.getSlotBytes() << ", " << pool.getMaxSlots() << ", " << pool.getPageActivation()
           << ", " << pool.getFixedBytes();
  llvm::SmallPtrSet<Operation *, 16> reachable;
  for (Mode mode : body.getOps<Mode>()) {
    auto caps = mode.getCaps();
    auto lists = mode.getAllowed();
    if (caps.size() != groups || lists.size() != groups)
      return mode.emitOpError("expected one cap and capability list per group, got ")
             << caps.size() << ", " << lists.size();
    uint64_t total = 0, scratch = 0;
    for (auto [cap, list] : llvm::zip_equal(caps, lists)) {
      if (!target.regs.realloc->contains(cap))
        return mode.emitOpError("illegal setmaxnreg value ") << cap;
      total += cap * threadsPerGroup;
      auto allowed = dyn_cast<ArrayAttr>(list);
      if (!allowed)
        return mode.emitOpError("expected capability list, got ") << list;
      uint64_t maxScratch = 0;
      for (Attribute entry : allowed) {
        auto ref = dyn_cast<FlatSymbolRefAttr>(entry);
        auto work = ref ? resolve<WorkType>(mode, ref.getValue()) : WorkType();
        if (!work)
          return mode.emitOpError("unknown work type ") << entry;
        if (work.getRegs() > cap)
          return mode.emitOpError()
                 << entry << " needs " << work.getRegs() << " registers, cap " << cap;
        if (work.getSmem() > memory)
          return work.emitOpError("scratch exceeds smem limit: ") << work.getSmem();
        // The four independent warps can all hold scratch at once. A
        // warpgroup item has exclusive use of the group allocation.
        uint64_t parallel = work.getExecutor() == Executor::warpgroup ? 1 : warpsPerGroup;
        maxScratch = std::max(maxScratch, parallel * work.getSmem());
        reachable.insert(work);
      }
      scratch += maxScratch;
    }
    if (total > registers)
      return mode.emitOpError("register allocation ") << total << " exceeds pool " << registers;
    auto launchQuantum = groups * threadsPerGroup * target.regs.realloc->step;
    auto usable = registers / launchQuantum * launchQuantum;
    if (total > usable)
      return mode.emitOpError("register allocation ")
             << total << " exceeds launch allocation " << usable;
    if (mode.getSlots() > pool.getMaxSlots() || mode.getActivationBytes() > memory)
      return mode.emitOpError("invalid page slots or activation bytes: ")
             << mode.getSlots() << ", " << mode.getActivationBytes();
    auto bytes = pool.getFixedBytes() + mode.getSlots() * pool.getSlotBytes() +
                 mode.getActivationBytes() + scratch;
    if (bytes > memory)
      return mode.emitOpError("smem bytes ") << bytes << " exceed " << memory;
    auto k = mode.getMmaInflight();
    if ((k != 1 && k != 2) || mode.getReservedSlots() < k + 1 ||
        mode.getReservedSlots() >= mode.getSlots() ||
        mode.getReservedActivation() < (k + 1) * pool.getPageActivation() ||
        mode.getReservedActivation() > mode.getActivationBytes() ||
        mode.getActivationBytes() - mode.getReservedActivation() < pool.getPageActivation())
      return mode.emitOpError(
                 "P6 requires chain capacity and one extra page, got slots and activation reserve ")
             << mode.getReservedSlots() << ", " << mode.getReservedActivation() << " at inflight "
             << k;
  }
  for (WorkType work : body.getOps<WorkType>())
    if (!reachable.contains(work))
      return work.emitOpError("no capable executor for @") << work.getSymName();
  if (reachable.empty())
    return config.emitOpError("no executable work types");
  return success();
}
} // namespace

LogicalResult Config::verifyRegions() {
  Block &body = getBody().front();
  if (!getWarpgroupsAttr())
    return success();
  for (auto &op : body)
    if (!isa<WorkType, Mode, Pool, Controller, LeaseLine, StaticLease, Opcode>(op))
      return op.emitOpError("unexpected operation in a capability configuration");
  auto pools = body.getOps<Pool>();
  auto controls = body.getOps<Controller>();
  if (!llvm::hasSingleElement(pools) || !llvm::hasSingleElement(controls))
    return emitOpError("expected exactly one pool and one controller");
  auto module = (*this)->getParentOfType<ModuleOp>();
  auto target = TargetSpec::read(module->getAttrOfType<DictionaryAttr>("jq.target"), "jq.target");
  if (!target)
    return emitOpError() << llvm::toString(target.takeError());
  auto device = DeviceInfo::read(module->getAttrOfType<DictionaryAttr>("jq.device"), "jq.device");
  if (!device)
    return emitOpError() << llvm::toString(device.takeError());
  auto control = *controls.begin();
  if (control.getCount() >= device->numSms || control.getTableIndexAttr().getInt() < 0 ||
      control.getPhi() >= (1u << 16) || (!control.getCount() && control.getPhi()))
    return control.emitOpError("invalid controller count, table or Q16 phi: ")
           << control.getCount() << ", " << control.getTableIndex() << ", " << control.getPhi();
  return verifyModes(*this, *target, *device, *pools.begin());
}

LogicalResult Opcode::verify() {
  auto work = resolve<WorkType>(*this, getWorktype());
  if (!work || getCode() != work.getCostIndex())
    return emitOpError("invalid work type or index ") << getWorktype() << ", " << getCode();
  return success();
}
} // namespace jq::warp
