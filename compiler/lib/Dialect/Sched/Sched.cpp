#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/IR.h"
#include "jq/Support/Schema.h"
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

static LogicalResult checkLayout(Operation *op, DictionaryAttr ranges, int64_t capacity) {
  if (ranges.empty() || capacity <= 0)
    return op->emitOpError("expected nonempty layout with positive capacity");
  SmallVector<std::pair<int64_t, int64_t>> intervals;
  for (NamedAttribute region : ranges) {
    auto span = dyn_cast<DenseI64ArrayAttr>(region.getValue());
    if (!span || span.size() != 2 || span[0] < 0 || span[1] <= 0 || span[0] > capacity - span[1])
      return op->emitOpError("invalid region ")
             << region.getName() << " = " << region.getValue() << " for capacity " << capacity;
    intervals.emplace_back(span[0], span[0] + span[1]);
  }
  llvm::sort(intervals);
  for (unsigned i = 1; i < intervals.size(); ++i)
    if (intervals[i].first < intervals[i - 1].second)
      return op->emitOpError("overlapping regions at ") << intervals[i].first;
  return success();
}

LogicalResult Kernel::verify() {
  auto layer = (*this)->getParentOfType<tile::Layer>();
  auto cfg =
      layer ? dyn_cast_or_null<warp::Config>(mlir::SymbolTable::lookupSymbolIn(layer, getConfig()))
            : warp::Config{};
  if (!cfg || getGridAttr().getInt() < 1 || getThreads() != cfg.getWarps() * 32 ||
      getSmemBytesAttr().getInt() < 1 || getBuckets().size() != 1 ||
      !llvm::is_contained(layer.getBuckets(), getBuckets().front()))
    return emitOpError("invalid launch configuration");
  Block &body = getBody().front();
  auto tables = body.getOps<Table>();
  {
    auto plans = body.getOps<Planning>();
    if (!llvm::hasSingleElement(tables) || !llvm::hasSingleElement(plans))
      return emitOpError("expected one static table and planning record");
    auto table = *tables.begin();
    bool prefix = integer(cfg.getChoicesAttr(), "prefix") > 0;
    auto seeds = table.getPrefixTableAttr();
    if (prefix != bool(seeds))
      return emitOpError("prefix assignment table disagrees with configuration");
    if (seeds) {
      int64_t e = integer(layer.getDims(), schema::E), grid = getGrid();
      auto map = cfg.getChoicesAttr().getAs<DenseI64ArrayAttr>("prefixOwners");
      auto groups = integer(cfg.getChoicesAttr(), "groups") / integer(cfg.getChoicesAttr(), "pair");
      if (!seeds.size() || seeds.size() % grid)
        return emitOpError("invalid prefix table length");
      SmallVector<bool> seen(e, false);
      for (auto [i, id] : llvm::enumerate(seeds.asArrayRef())) {
        if (id == -1)
          continue;
        if (id < 0 || id >= e || seen[id] ||
            i / (seeds.size() / grid) != (map.empty() ? id % grid : map[id] / groups))
          return emitOpError("invalid prefix assignment at ") << i;
        seen[id] = true;
      }
      if (llvm::is_contained(seen, false))
        return emitOpError("invalid prefix assignment: missing expert");
    }
    auto offsets = table.getOffsets();
    if (offsets.size() != getGrid() + 1 || offsets.front() != 0 || !llvm::is_sorted(offsets) ||
        table.getCommands().size() % 15 ||
        offsets.back() != int64_t(table.getCommands().size() / 15))
      return emitOpError("invalid static command offsets or record size");
    auto plan = *plans.begin();
    if (!plan.getVariants() || llvm::any_of(plan.getSelectOwners(), [&](int64_t rank) {
          return rank < 0 || rank >= int64_t(getGrid());
        }))
      return emitOpError("invalid planning variants or select owner");
  }
  if (!llvm::hasSingleElement(body.getOps<Events>()) ||
      !llvm::hasSingleElement(body.getOps<Workspace>()) ||
      !llvm::hasSingleElement(body.getOps<Smem>()))
    return emitOpError("expected one plan, event layout, workspace layout, and smem layout");
  auto workspace = *body.getOps<Workspace>().begin();
  auto events = *body.getOps<Events>().begin();
  auto smem = *body.getOps<Smem>().begin();
  auto bytes = workspace->getAttrOfType<IntegerAttr>("bytes");
  if (!bytes)
    return workspace.emitOpError("missing byte capacity");
  if (failed(checkLayout(workspace, workspace.getRanges(), bytes.getInt())) ||
      failed(checkLayout(smem, smem.getRanges(), getSmemBytesAttr().getInt())))
    return failure();
  auto span = workspace.getRanges().getAs<DenseI64ArrayAttr>(schema::events);
  if (!span || span[1] % 4)
    return workspace.emitOpError("expected whole counter region");
  return checkLayout(events, events.getRanges(), span[1] / 4);
}
} // namespace jq::sched
