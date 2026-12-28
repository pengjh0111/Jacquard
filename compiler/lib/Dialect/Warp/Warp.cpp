#include "jq/Dialect/Warp/Warp.h"
#include "jq/Dialect/Tile/Tile.h"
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

namespace heddle::warp {
void WarpDialect::initialize() {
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
} // namespace heddle::warp

namespace heddle::warp {
namespace {
template <class Op> Op resolve(Operation *op, StringRef name) {
  return dyn_cast_or_null<Op>(mlir::SymbolTable::lookupSymbolIn(op->getParentOp(), name));
}
LogicalResult registered(WorkType op, StringRef impl) {
  auto module = op->getParentOfType<ModuleOp>();
  auto ops = module->getAttrOfType<ArrayAttr>("jq.ops");
  if (ops)
    for (auto value : ops) {
      auto entry = dyn_cast<DictionaryAttr>(value);
      auto name = entry ? entry.getAs<StringAttr>("name") : StringAttr();
      if (name && name.getValue() == impl) {
        auto warps = entry.getAs<IntegerAttr>("participant_warps");
        auto handoff = entry.getAs<StringAttr>("handoff");
        StringRef boundary;
        switch (op.getKind()) {
        case WorkKind::chain:
          boundary = "mma_drain";
          break;
        case WorkKind::feed:
          boundary = "page_full";
          break;
        case WorkKind::control:
          boundary = "issue";
          break;
        case WorkKind::combine:
          boundary = "final_store";
          break;
        }
        if (!warps || warps.getInt() != (op.getKind() == WorkKind::chain ? jq::warpsPerGroup : 1) ||
            !handoff || handoff.getValue() != boundary)
          return op.emitOpError("registry participant_warps or handoff mismatch for @")
                 << impl << ", expected " << boundary;
        return success();
      }
    }
  return op.emitOpError("unknown registry implementation @") << impl;
}
} // namespace

LogicalResult WorkType::verify() {
  if (getRegsAttr().getInt() < 1 || getSmemAttr().getInt() < 0 || getCostIndexAttr().getInt() < 0)
    return emitOpError("invalid registers, scratch bytes or cost index: ")
           << getRegs() << ", " << getSmem() << ", " << getCostIndex();
  bool valid = false;
  switch (getKind()) {
  case WorkKind::chain:
    valid = getExecutor() == Executor::warpgroup || getExecutor() == Executor::pair;
    break;
  default:
    valid = getExecutor() == Executor::warp;
    break;
  }
  if (!valid)
    return emitOpError("invalid executor ")
           << stringifyExecutor(getExecutor()) << " for " << stringifyWorkKind(getKind());
  auto shape = getParams().getAs<ChainShapeAttr>("shape");
  auto supply = getParams().getAs<SupplyAttr>("supply");
  if (getKind() == WorkKind::chain) {
    if (!shape || !supply)
      return emitOpError("missing chain shape or supply protocol");
    bool pair = shape.getValue() == ChainShape::share_weight ||
                shape.getValue() == ChainShape::share_activation;
    if (pair != (getExecutor() == Executor::pair) || (pair && supply.getValue() != Supply::self))
      return emitOpError("shape requires matching collective and pair self supply");
  } else if (shape || supply)
    return emitOpError("only a chain has a shape and supply protocol");
  if (auto other = getParams().get("single_row_impl")) {
    auto ref = dyn_cast<FlatSymbolRefAttr>(other);
    if (!ref || getKind() != WorkKind::chain || shape.getValue() != ChainShape::row)
      return emitOpError("single_row_impl requires a row chain and a symbol reference");
    if (failed(registered(*this, ref.getValue())))
      return failure();
  }
  return registered(*this, getImpl());
}

LogicalResult LeaseLine::verify() {
  if (getSplitIndexAttr().getInt() < 0 || getSnapIndexAttr().getInt() < 0)
    return emitOpError("invalid split or snap table index: ")
           << getSplitIndex() << ", " << getSnapIndex();
  DenseI64ArrayAttr reads;
  auto layer = (*this)->getParentOfType<tileview::Layer>();
  if (layer && !getIsStatic() && getProjection() == Projection::w2)
    for (auto dep : layer.getOps<tileview::Dep>())
      if (dep.getGoal() == tileview::Goal::expert_rows)
        reads = dep.getReadRangesAttr();
  if (getReadRangesAttr() != reads)
    return emitOpError("read_ranges does not match routed hidden dependency");
  // Stage and projection strictly order all cross-line edges. Coordinates
  // within the two lines refer to the same expert and token block.
  auto rank = [](LeaseLine line) { return std::pair(line.getProjection(), !line.getIsStatic()); };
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
  if (!(line && line.getIsStatic()))
    return emitOpError("expected a static line, got @") << getSource();
  return success();
}

namespace {
LogicalResult verifyPool(Block &body, Pool pool, const jq::TargetSpec &target) {
  if (pool.getFullArrivals() != jq::warpSize + 1 ||
      pool.getEmptyArrivals() != 2 * jq::warpsPerGroup)
    return pool.emitOpError("incorrect full or empty participation budget");
  if (pool.getInitialPhase() != 0 || !pool.getDepth() || pool.getDepth() > 32)
    return pool.emitOpError("invalid initial phase or window depth");
  auto k = pool.getPageK();
  if (k.size() != 2 || !llvm::all_of(k, [&](auto p) {
        return p > 0 && p <= int64_t(pool.getSlotBytes() / 2) && p % (jq::panelBytes / 2) == 0;
      }))
    return pool.emitOpError("expected two positive panel-aligned K ranges");
  auto bytes = pool.getSlotBytes() + pool.getPageActivation();
  if (!pool.getUnitBytes() || pool.getUnitBytes() % 1024 || bytes % pool.getUnitBytes() ||
      bytes / pool.getUnitBytes() * pool.getDepth() > 64)
    return pool.emitOpError("invalid contiguous allocation unit or window extent");
  auto rows = pool.getWeightRows(), tokens = pool.getTokenRows();
  auto consumers = pool.getConsumers();
  if (consumers.empty() || rows.size() != consumers.size() || tokens.size() != consumers.size())
    return pool.emitOpError("missing consumer or tile extent");
  llvm::SmallPtrSet<Operation *, 8> producers, readers;
  for (auto ref : pool.getSuppliers().getAsRange<FlatSymbolRefAttr>()) {
    auto op = resolve<WorkType>(pool, ref.getValue());
    if (!op || op.getKind() == WorkKind::combine || !producers.insert(op).second)
      return pool.emitOpError("invalid or repeated supplier ") << ref;
  }
  for (auto [i, ref] : llvm::enumerate(consumers.getAsRange<FlatSymbolRefAttr>())) {
    auto op = resolve<WorkType>(pool, ref.getValue());
    if (!op || op.getKind() != WorkKind::chain || !readers.insert(op).second)
      return pool.emitOpError("invalid consumer or duplicate release ") << ref;
    auto params = op.getParams();
    auto family = params.getAs<ChainShapeAttr>("shape");
    auto n = params.getAs<IntegerAttr>("N"), states = params.getAs<IntegerAttr>("S");
    if (!family || !n || !states || n.getInt() < 1 || n.getInt() > 256 || states.getInt() < 1 ||
        states.getInt() > 2)
      return pool.emitOpError("invalid MMA shape for ") << ref;
    auto name = family.getValue();
    bool token = name == ChainShape::token;
    auto m = target.mma.m;
    auto height =
        token ? n.getInt() : m * states.getInt() * (name == ChainShape::share_activation ? 2 : 1);
    auto width = token ? m : n.getInt() * (name == ChainShape::share_weight ? 2 : 1);
    auto stride = std::max(k[0], k[1]) * 2;
    if (rows[i] != height || tokens[i] != width || height * stride > int64_t(pool.getSlotBytes()) ||
        width * stride > int64_t(pool.getPageActivation()))
      return pool.emitOpError("incorrect transaction extent for ") << ref;
  }
  for (auto op : body.getOps<WorkType>()) {
    if (op.getKind() == WorkKind::chain && !readers.contains(op))
      return pool.emitOpError("missing consumer ") << op.getSymName();
    if (op.getKind() != WorkKind::combine && !producers.contains(op))
      return pool.emitOpError("missing supplier ") << op.getSymName();
  }
  return success();
}
LogicalResult verifyModes(Config config, const jq::TargetSpec &target, const jq::DeviceInfo &device,
                          Pool pool) {
  Block &body = config.getBody().front();
  uint64_t groups = config.getWarpgroups().value_or(0);
  if (!groups || groups > target.threadsPerCtaMax / jq::threadsPerGroup ||
      config.getWarps() != groups * jq::warpsPerGroup ||
      config.getThreads() != groups * jq::threadsPerGroup)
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
  if (failed(verifyPool(body, pool, target)))
    return failure();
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
      total += cap * jq::threadsPerGroup;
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
        if (work.getExecutor() == Executor::pair &&
            (groups != 2 || lists[0] != lists[1] || caps[0] != caps[1]))
          return mode.emitOpError("paired chain requires two identical members for ") << entry;
        uint64_t parallel = work.getExecutor() == Executor::warp ? jq::warpsPerGroup : 1;
        maxScratch = std::max(maxScratch, parallel * work.getSmem());
        reachable.insert(work);
      }
      scratch += maxScratch;
    }
    if (total > registers)
      return mode.emitOpError("register allocation ") << total << " exceeds pool " << registers;
    auto launchQuantum = groups * jq::threadsPerGroup * target.regs.realloc->step;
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
    if (k > 2 || k >= pool.getDepth() || mode.getReservedSlots() != pool.getDepth() ||
        mode.getReservedSlots() >= mode.getSlots() ||
        mode.getReservedActivation() != pool.getDepth() * pool.getPageActivation() ||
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
  auto target =
      jq::TargetSpec::read(module->getAttrOfType<DictionaryAttr>("jq.target"), "jq.target");
  if (!target)
    return emitOpError() << llvm::toString(target.takeError());
  auto device =
      jq::DeviceInfo::read(module->getAttrOfType<DictionaryAttr>("jq.device"), "jq.device");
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
} // namespace heddle::warp
