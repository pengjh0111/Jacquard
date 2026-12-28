#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/Capabilities.h"
#include "jq/Support/Derived.h"
#include "jq/Support/IR.h"
#include "jq/Support/Schema.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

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

namespace {
class Layout {
public:
  explicit Layout(Builder &builder) : b(builder) {}

  void add(llvm::StringRef name, int64_t size, int64_t align = 1) {
    end = llvm::alignTo(end, align);
    regions.append(name, b.getDenseI64ArrayAttr({end, size}));
    end += size;
  }

  DictionaryAttr attr() { return regions.getDictionary(b.getContext()); }
  int64_t bytes() const { return end; }

private:
  Builder &b;
  NamedAttrList regions;
  int64_t end = 0;
};

} // namespace
FailureOr<RoutedBindings> bindLines(warp::Config config, const jq::Capabilities &c,
                                    const jq::TargetSpec &target) {
  auto layer = config->getParentOfType<tileview::Layer>();
  auto &body = config.getBody().front();
  bool shared = bool(layer.getDims().get(jq::schema::Is));
  llvm::SmallDenseSet<std::pair<warp::Projection, unsigned>> lines;
  llvm::SmallDenseSet<Attribute> placements;
  RoutedBindings binding{};
  for (auto item : body.getOps<warp::StaticLease>()) {
    auto mapping = item.getPlacement();
    auto workers = mapping.getAs<IntegerAttr>("workers");
    if (!placements.insert(item.getSourceAttr()).second || mapping.size() != 1 || !workers ||
        workers.getInt() != c.workers) {
      item.emitOpError("duplicate or inconsistent static placement for ")
          << item.getSourceAttr() << ": " << mapping << ", expected workers " << c.workers;
      return failure();
    }
  }
  for (auto line : body.getOps<warp::LeaseLine>()) {
    bool down = line.getProjection() == warp::Projection::w2;
    bool local = line.getIsStatic();
    if (!lines.insert({line.getProjection(), local}).second || (local && !shared)) {
      line.emitOpError("duplicate or unreachable projection ") << line.getSymName();
      return failure();
    }
    // LeaseLine verifies the identity of the required Up. Any other
    // edge would need a different wait in the worker.
    if (line.getAfter().size() != size_t(down)) {
      line.emitOpError("unsupported predecessors ")
          << line.getAfter() << " at " << line.getSymName();
      return failure();
    }
    if (local) {
      if (!placements.erase(FlatSymbolRefAttr::get(line.getSymNameAttr())) ||
          line.getRecordStride() || line.getBands()) {
        line.emitOpError("missing static placement or routed fields on static line ")
            << line.getSymName();
        return failure();
      }
      continue;
    }
    if (!line.getRecordStride() || *line.getRecordStride() != uint64_t(c.recordStride)) {
      line.emitOpError("invalid grouped record stride for ")
          << line.getSymName() << ", expected " << c.recordStride;
      return failure();
    }
    if (down != line.getBands().has_value()) {
      line.emitOpError("expected bands only on routed Down, got ") << line.getSymName();
      return failure();
    }
    if (down) {
      binding.stride = *line.getRecordStride();
      binding.bands = *line.getBands();
      if (auto reads = line.getReadRanges())
        binding.parts = reads->size() / 2;
    }
  }
  if (!placements.empty() || lines.size() != size_t(shared ? 4 : 2)) {
    config.emitOpError("incomplete projection lines or static placements, got ")
        << lines.size() << " lines and " << placements.size() << " unbound placements";
    return failure();
  }
  auto bands = c.sliced ? 2 * jq::integer(layer.getDims(), jq::schema::I) / target.mma.m : 0;
  if (binding.bands != bands) {
    config.emitOpError("inconsistent routed band count ")
        << binding.bands << ", expected " << bands;
    return failure();
  }
  return binding;
}

FailureOr<Storage> deriveStorage(tileview::Layer layer, const jq::Capabilities &c,
                                 const jq::TargetSpec &target, int64_t bands, bool trace) {
  Builder b(layer.getContext());
  auto stride = c.recordStride;
  auto hidden = tileview::routedHiddenLayout(layer);
  if (failed(hidden)) {
    layer.emitOpError("missing routed hidden projection");
    return failure();
  }
  auto dim = [&](StringRef k) {
    auto v = layer.getDims().getAs<IntegerAttr>(k);
    return v ? v.getInt() : 0;
  };
  auto h = dim(jq::schema::H), i = dim(jq::schema::I), e = dim(jq::schema::E),
       k = dim(jq::schema::K), batch = c.maxTokens, pairs = k * batch;
  auto rows = (2 * i + h) / target.mma.m;
  if (h > UINT16_MAX || i > UINT16_MAX || e > UINT16_MAX || k > 32 || batch > UINT16_MAX ||
      pairs * rows * c.maxParts > INT32_MAX || pairs > UINT16_MAX * 8LL || stride * e > INT32_MAX) {
    layer.emitError("dimensions exceed worker descriptor or lease index range");
    return failure();
  }
  Layout events(b), workspace(b), smem(b);
  events.add("counts", e);
  events.add("logits_done", 1);
  events.add("select_done", 1);
  events.add("global_done", 1);
  events.add("workers_ready", 1);
  if (c.controllers) {
    events.add("mail", 4 * c.workers);
    workspace.add("inboxes", 16 * c.workers * c.inbox, 16);
    workspace.add("credits", 16 * c.workers * (c.inbox + c.active + 2), 16);
  }
  events.add("pack_done", e);
  events.add("h",
             (pairs + (dim(jq::schema::Is) ? batch : 0)) * std::max<int64_t>(1, (bands + 31) / 32));
  events.add("cut", pairs * rows);
  events.add("combine", batch * h / target.mma.m);
  events.add("departure", 1);
  auto leaseCount = pairs * rows * c.maxParts +
                    (dim(jq::schema::Is) ? batch * (2 * dim(jq::schema::Is) + h) / 64 : 0);
  workspace.add("generation", 8);
  workspace.add("leases", 8 * leaseCount, 8);
  workspace.add("progress", 64 * c.workers, 64);
  workspace.add("pairs", 4 * stride * e, 16);
  workspace.add("targets", 4 * batch);
  if (layer.getMode() == heddle::dynamic_graph::Mode::internal)
    workspace.add("logits", 4 * batch * e * c.splits, 16);
  workspace.add("packed", 2 * pairs * h, 128);
  workspace.add("hidden", hidden->bytes(pairs), 128);
  if (dim(jq::schema::Is)) {
    workspace.add("shared_h", 2 * batch * dim(jq::schema::Is), 128);
    workspace.add("shared_out", 2 * batch * h, 128);
  }
  workspace.add("slots", 2 * pairs * h, 16);
  workspace.add("partials", 4 * pairs * (2 * i + h) * c.maxParts, 128);
  workspace.add(jq::schema::events, 8 * events.bytes(), 16);
  if (trace)
    workspace.add(
        jq::schema::trace,
        64 * (1 + c.traceRecords) * (c.workers + c.controllers) * (c.threads / jq::warpSize), 64);
  smem.add("metadata", c.smem - c.slots * c.slotBytes - c.actSlots * c.actBytes - c.residentBytes);
  smem.add("pages", c.slots * c.slotBytes);
  smem.add("activation", c.actSlots * c.actBytes + c.residentBytes);

  return Storage{events.attr(), workspace.attr(), smem.attr(), workspace.bytes()};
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
  if (failed(checkLayout(events, events.getRanges(), span[1] / 8)))
    return failure();

  // A disjoint layout can still omit or truncate a live region. Check the
  // exact storage contract before an emitter can index the first entry.
  auto module = layer->getParentOfType<ModuleOp>();
  if (!module)
    return emitOpError("expected enclosing module");
  auto cfgData = jq::Capabilities::from(module);
  if (!cfgData)
    return emitOpError() << llvm::toString(cfgData.takeError());
  auto &c = *cfgData;
  auto target =
      jq::TargetSpec::read(module->getAttrOfType<DictionaryAttr>("jq.target"), "jq.target");
  if (!target)
    return emitOpError() << llvm::toString(target.takeError());
  if (getNvccArch() != target->nvccArch || getTargetName() != target->name ||
      getComputeCapability() != llvm::ArrayRef<int64_t>(target->capability))
    return emitOpError("target disagrees with jq.target: ")
           << getTargetName() << ", " << getNvccArch() << ", " << getComputeCapabilityAttr();
  if (getStaticPlacement() != StaticPlacement::round_robin)
    return emitOpError("unsupported static placement ")
           << stringifyStaticPlacement(getStaticPlacement());
  if (getGridAttr().getInt() != c.workers + c.controllers ||
      getThreadsAttr().getInt() != c.threads || getSmemBytesAttr().getInt() != c.smem)
    return emitOpError("launch disagrees with schedule: grid ")
           << getGrid() << ", threads " << getThreads() << ", smem_bytes " << getSmemBytes();
  auto entries = layer.getOps<Kernel>();
  if (std::distance(entries.begin(), entries.end()) != int64_t(c.entries.size()))
    return emitOpError("entry count disagrees with schedule");
  for (auto [idx, kernel] : llvm::enumerate(entries)) {
    if (kernel != *this)
      continue;
    auto &entry = c.entries[idx];
    if (getInterval()[0] != entry.first || getInterval()[1] != entry.last)
      return emitOpError("interval disagrees with schedule: ")
             << getIntervalAttr() << ", expected [" << entry.first << ", " << entry.last << "]";
  }
  if ((getDispatch() == Dispatch::direct) != c.direct)
    return emitOpError("dispatch disagrees with compile.dispatch: ")
           << stringifyDispatch(getDispatch());
  if (getFeedOffsetAttr().getInt() != c.feedOffset())
    return emitOpError("inconsistent feed_offset ")
           << getFeedOffset() << ", expected " << c.feedOffset();
  auto bound = bindLines(cfg, c, *target);
  if (failed(bound))
    return failure();
  if (getReadPartsAttr().getInt() != bound->parts)
    return emitOpError("read_parts disagrees with lease read_ranges: ") << getReadParts();
  if (getRecordStrideAttr().getInt() != bound->stride || getBandsAttr().getInt() != bound->bands)
    return emitOpError("record stride or bands disagree with schedule: ")
           << getRecordStride() << ", " << getBands();
  auto expected = deriveStorage(layer, c, *target, bound->bands, getTrace());
  if (failed(expected))
    return failure();
  if (bytes.getInt() != expected->bytes)
    return workspace.emitOpError("byte capacity ")
           << bytes.getInt() << ", expected " << expected->bytes;
  auto match = [](Operation *op, DictionaryAttr actual, DictionaryAttr required) -> LogicalResult {
    for (auto field : required) {
      auto value = actual.get(field.getName());
      if (!value)
        return op->emitOpError("missing region ") << field.getName();
      if (value != field.getValue())
        return op->emitOpError("inconsistent region ")
               << field.getName() << ": " << value << ", expected " << field.getValue();
    }
    for (auto field : actual)
      if (!required.get(field.getName()))
        return op->emitOpError("unexpected region ") << field.getName();
    return success();
  };
  if (failed(match(events, events.getRanges(), expected->events)) ||
      failed(match(workspace, workspace.getRanges(), expected->workspace)))
    return failure();
  return match(smem, smem.getRanges(), expected->smem);
}
} // namespace heddle::execplan
