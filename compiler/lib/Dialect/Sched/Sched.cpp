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

namespace heddle::execplan {
void ExecPlanDialect::initialize() {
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
  auto layer = (*this)->getParentOfType<heddle::tileview::Layer>();
  auto cfg = layer ? dyn_cast_or_null<heddle::warp::Config>(
                         mlir::SymbolTable::lookupSymbolIn(layer, getConfig()))
                   : heddle::warp::Config{};
  if (!cfg || getGridAttr().getInt() < 1 || getThreads() != cfg.getWarps() * 32 ||
      getSmemBytesAttr().getInt() < 1 || getInterval().size() != 2 || getInterval().front() < 1 ||
      getInterval().back() < getInterval().front() ||
      getInterval().back() > jq::integer(layer.getDims(), jq::schema::Bmax))
    return emitOpError("invalid launch configuration");
  uint64_t parts = 0;
  for (auto line : cfg.getBody().front().getOps<heddle::warp::LeaseLine>())
    if (auto ranges = line.getReadRanges())
      parts = ranges->size() / 2;
  if (getReadParts() != parts)
    return emitOpError("read_parts disagrees with lease read_ranges");
  Block &body = getBody().front();
  if (!llvm::hasSingleElement(body.getOps<Events>()) ||
      !llvm::hasSingleElement(body.getOps<Workspace>()) ||
      !llvm::hasSingleElement(body.getOps<Smem>()))
    return emitOpError("expected one event layout, workspace layout, and smem layout");
  auto workspace = *body.getOps<Workspace>().begin();
  auto events = *body.getOps<Events>().begin();
  auto smem = *body.getOps<Smem>().begin();
  auto bytes = workspace->getAttrOfType<IntegerAttr>("bytes");
  if (!bytes)
    return workspace.emitOpError("missing byte capacity");
  if (failed(checkLayout(workspace, workspace.getRanges(), bytes.getInt())) ||
      failed(checkLayout(smem, smem.getRanges(), getSmemBytesAttr().getInt())))
    return failure();
  auto span = workspace.getRanges().getAs<DenseI64ArrayAttr>(jq::schema::events);
  if (!span || span[1] % 8)
    return workspace.emitOpError("expected two whole counter banks");
  return checkLayout(events, events.getRanges(), span[1] / 8);
}
} // namespace heddle::execplan
