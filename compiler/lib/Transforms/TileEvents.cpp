#include "jq/Dialect/Tile/Tile.h"
#include "jq/Support/IR.h"
#include "jq/Support/Schema.h"
#include "jq/Transforms/Passes.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringMap.h"

using namespace mlir;

namespace jq {
#define GEN_PASS_DEF_TILEEVENTS
#include "jq/Transforms/Passes.h.inc"

namespace {
struct Access {
  tile::Family family;
  Operation *operation;
  tile::RowsAttr rows;
  int64_t taskSize = 0;
};

struct EventRule {
  Attribute extent;
  tile::IndexAttr notify, index;
  tile::CountKind kind;
  int64_t value, shared = 0;
};

class EventsBuilder {
public:
  explicit EventsBuilder(tile::Layer layer) : layer(layer), b(layer) {}

  LogicalResult run() {
    Block &body = layer.getBody().front();
    auto plans = body.getOps<tile::RoutePlan>();
    if (!llvm::hasSingleElement(plans))
      return layer.emitOpError("jq-tile-events: expected one route plan");
    auto plan = *plans.begin();
    llvm::StringMap<tile::Buffer> buffers;
    for (auto buffer : body.getOps<tile::Buffer>())
      buffers.try_emplace(buffer.getSymName(), buffer);
    llvm::SmallVector<llvm::StringRef> order;
    auto recordWrite = [&](llvm::StringRef buffer, Access access) {
      auto [writer, first] = writers.try_emplace(buffer);
      if (first)
        order.push_back(buffer);
      writer->second.push_back(access);
    };
    for (auto family : body.getOps<tile::Family>()) {
      for (auto &op : family.getBody().front()) {
        if (auto store = llvm::dyn_cast<tile::Store>(op))
          recordWrite(store.getBuffer(), {family, store, store.getRows()});
        else if (auto gather = llvm::dyn_cast<tile::Gather>(op))
          readers[gather.getBuffer()].push_back({family, gather, gather.getRows()});
        else if (auto topk = llvm::dyn_cast<tile::TopkSelect>(op)) {
          Access task{family, topk, {}, static_cast<int64_t>(topk.getTaskSize())};
          readers[topk.getPartials()].push_back(task);
          recordWrite(topk.getIds(), task);
          recordWrite(topk.getWeights(), task);
        } else if (auto combine = llvm::dyn_cast<tile::Combine>(op)) {
          Access task{family, combine, {}, static_cast<int64_t>(combine.getTaskSize())};
          for (auto name : {combine.getStaging(), combine.getIds(), combine.getWeights()})
            readers[name].push_back(task);
        } else if (llvm::isa<tile::Wait, tile::Notify>(op)) {
          return op.emitError("jq-tile-events: operation already has derived events");
        }
      }
    }
    readers[plan.getBuffer()].push_back({{}, plan, {}});
    for (auto name : order) {
      auto buffer = buffers.lookup(name);
      if (!buffer)
        return layer.emitOpError("jq-tile-events: write to unknown buffer @") << name;
      if (!readers.contains(name))
        continue;
      if (failed(connect(buffer, plan)))
        return failure();
    }
    return success();
  }

private:
  using Accesses = llvm::SmallVector<Access, 2>;

  int64_t constantExtent(tile::Family family, ArrayRef<StringAttr> fixed) {
    int64_t extent = 1;
    for (auto v : family.getDomain().getAsRange<tile::VarAttr>())
      if (v.getKind() == tile::ExtentKind::static_ && !llvm::is_contained(fixed, v.getName()))
        extent *= *v.getValue();
    return extent;
  }

  std::optional<EventRule> rule(Access from, Access to) {
    using namespace tile;
    auto ctx = b.getContext();
    auto source = from.rows ? std::optional(from.rows.getKind()) : std::nullopt;
    auto target = to.rows ? std::optional(to.rows.getKind()) : std::nullopt;
    auto var = [&](RowsAttr rows) {
      return IndexAttr::get(ctx, IndexKind::var, rows.getIndices().front(), {});
    };
    auto task = [&](IndexKind kind) {
      for (auto v : to.family.getDomain().getAsRange<VarAttr>())
        if (v.getKind() == ExtentKind::token_tasks)
          return IndexAttr::get(ctx, kind, v.getName(), {});
      return IndexAttr{};
    };
    if (!source && !target && llvm::isa<TopkSelect>(from.operation) &&
        llvm::isa<RoutePlan, Combine>(to.operation))
      return EventRule{{}, {}, {}, CountKind::token_tasks, from.taskSize};
    if (!source)
      return std::nullopt;
    auto tiles = constantExtent(from.family, from.rows.getIndices());
    if (source == RowsKind::dense &&
        (target == RowsKind::dense || llvm::isa<TopkSelect>(to.operation))) {
      auto index = to.rows ? var(to.rows) : task(IndexKind::block_of);
      if (!index)
        return std::nullopt;
      return EventRule{EventSpaceAttr::get(ctx, EventSpace::token_blocks), var(from.rows), index,
                       CountKind::const_, tiles};
    }
    if (source == RowsKind::csr_slots && target == RowsKind::csr_slots)
      return EventRule{layer.getDims().get(schema::E), var(from.rows), var(to.rows),
                       CountKind::per_chain, tiles};
    if ((source == RowsKind::csr_pairs || source == RowsKind::shared_rows) &&
        llvm::isa<Combine>(to.operation)) {
      bool routed = source == RowsKind::csr_pairs;
      auto rows = RowsAttr::get(ctx, routed ? RowsKind::csr_tokens : RowsKind::dense,
                                from.rows.getIndices());
      auto wait = task(IndexKind::tokens);
      if (!wait)
        return std::nullopt;
      return EventRule{EventSpaceAttr::get(ctx, EventSpace::tokens),
                       IndexAttr::get(ctx, IndexKind::rows, {}, rows),
                       wait,
                       CountKind::per_pair,
                       routed ? tiles : 0,
                       routed ? 0 : tiles};
    }
    return std::nullopt;
  }

  LogicalResult connect(tile::Buffer buffer, tile::RoutePlan plan) {
    auto bufferName = buffer.getSymName();
    auto &producers = writers[bufferName];
    // A top-k operation publishes both outputs with the same scalar counter.
    if (producers.size() == 1 && llvm::isa<tile::TopkSelect>(producers.front().operation) &&
        sharedEvents.contains(producers.front().operation))
      return success();
    auto eventName = (llvm::Twine("ev_") + bufferName).str();
    auto eventRef = FlatSymbolRefAttr::get(b.getContext(), eventName);
    b.setInsertionPoint(plan);
    auto location = buffer.getLoc();
    std::optional<Attribute> space;
    llvm::SmallPtrSet<Operation *, 4> published;
    for (auto consumer : readers[bufferName]) {
      if (consumer.family && llvm::all_of(producers, [&](const Access &from) {
            return from.family == consumer.family;
          }))
        continue;
      std::optional<EventRule> wait;
      for (auto producer : producers) {
        auto edge = rule(producer, consumer);
        if (!edge || (wait && (wait->kind != edge->kind || wait->index != edge->index)) ||
            (space && *space != edge->extent)) {
          auto emit = consumer.operation->emitError("jq-tile-events: no event rule for @");
          emit << producer.family.getFamilyName() << " ("
               << (producer.rows ? tile::stringifyRowsKind(producer.rows.getKind()) : "tokens")
               << ") -> @" << (consumer.family ? consumer.family.getFamilyName() : "plan") << " ("
               << (consumer.rows ? tile::stringifyRowsKind(consumer.rows.getKind()) : "tokens")
               << ") on @" << bufferName;
          return failure();
        }
        space = edge->extent;
        if (published.insert(producer.operation).second) {
          OpBuilder::InsertionGuard guard(b);
          b.setInsertionPointToEnd(&producer.family.getBody().front());
          NamedAttrList attrs;
          attrs.append("event", eventRef);
          if (edge->notify)
            attrs.append("index", edge->notify);
          createOp<tile::Notify>(b, location, attrs.getAttrs());
        }
        if (wait) {
          wait->value += edge->value;
          wait->shared += edge->shared;
        } else {
          wait = edge;
        }
      }
      auto target = tile::CountAttr::get(b.getContext(), wait->kind, wait->value,
                                         wait->shared > 0 ? std::optional<int64_t>(wait->shared)
                                                          : std::nullopt);
      if (consumer.operation == plan.getOperation()) {
        plan->setAttr("after", eventRef);
        plan->setAttr("target", target);
      } else {
        OpBuilder::InsertionGuard guard(b);
        auto &program = consumer.family.getBody().front();
        auto insertion =
            llvm::find_if(program, [](Operation &op) { return !llvm::isa<tile::Wait>(op); });
        b.setInsertionPoint(&program, insertion);
        NamedAttrList attrs({b.getNamedAttr("event", eventRef), b.getNamedAttr("target", target)});
        if (wait->index)
          attrs.append("index", wait->index);
        createOp<tile::Wait>(b, location, attrs.getAttrs());
      }
    }
    if (space) {
      auto indices = *space ? b.getArrayAttr({*space}) : b.getArrayAttr({});
      createOp<tile::Event>(b, location,
                            {b.getNamedAttr("sym_name", b.getStringAttr(eventName)),
                             b.getNamedAttr("indices", indices)});
      if (producers.size() == 1 && llvm::isa<tile::TopkSelect>(producers.front().operation))
        sharedEvents.insert(producers.front().operation);
    }
    return success();
  }

  tile::Layer layer;
  OpBuilder b;
  llvm::StringMap<Accesses> writers, readers;
  llvm::SmallPtrSet<Operation *, 4> sharedEvents;
};

LogicalResult connect(tile::Layer layer) {
  using namespace tile;
  if (!layer.getOps<Dep>().empty())
    return layer.emitOpError("dependencies already materialized");
  auto &body = layer.getBody().front();
  OpBuilder b(layer.getContext());
  b.setInsertionPointToEnd(&body);
  auto *ctx = b.getContext();
  llvm::DenseMap<Attribute, Operation *> writers;
  for (auto &op : body) {
    if (auto c = dyn_cast<Contract>(op))
      writers[c.getDestAttr()] = &op;
    if (auto s = dyn_cast<tile::Select>(op)) {
      writers[s.getIdsAttr()] = &op;
      writers[s.getWeightsAttr()] = &op;
    }
  }
  llvm::DenseMap<Operation *, FlatSymbolRefAttr> events;
  auto edge = [&](Operation *source, Operation *sink, FlatSymbolRefAttr buffer, Granularity scope,
                  Goal goal) {
    auto unit = GranularityAttr::get(ctx, scope);
    auto symbol = [&](Operation *op) {
      return FlatSymbolRefAttr::get(ctx, SymbolTable::getSymbolName(op).getValue());
    };
    NamedAttrList attrs({b.getNamedAttr("source", symbol(source)),
                         b.getNamedAttr("sink", symbol(sink)), b.getNamedAttr("buffer", buffer),
                         b.getNamedAttr("granularity", unit),
                         b.getNamedAttr("goal", GoalAttr::get(ctx, goal))});
    if (scope != Granularity::local) {
      // Both W2 producers contribute to the same last-arrival counter.
      auto key = isa<Join>(sink) ? sink : source;
      auto &ref = events[key];
      if (!ref) {
        auto name = b.getStringAttr(("ready_" + symbol(key).getValue()).str());
        createOp<Event>(b, layer.getLoc(),
                        {b.getNamedAttr("sym_name", name),
                         b.getNamedAttr("indices", b.getArrayAttr({})),
                         b.getNamedAttr("granularity", unit)});
        ref = FlatSymbolRefAttr::get(name);
      }
      attrs.append("event", ref);
    }
    createOp<Dep>(b, layer.getLoc(), attrs.getAttrs());
  };
  for (auto &op : body) {
    if (auto select = dyn_cast<tile::Select>(op)) {
      auto *source = writers.lookup(select.getLogitsAttr());
      if (!source)
        return op.emitOpError("missing logits producer");
      edge(source, &op, select.getLogitsAttr(), Granularity::global, Goal::router_units);
    } else if (auto plan = dyn_cast<Plan>(op)) {
      // The selector's global edges are elided for each replicated configuration.
      for (auto buffer : {plan.getIdsAttr(), plan.getWeightsAttr()})
        if (auto *source = writers.lookup(buffer))
          edge(source, &op, buffer, Granularity::global, Goal::valid_tasks);
      for (auto ref : plan.getLines())
        edge(&op, SymbolTable::lookupSymbolIn(layer, cast<FlatSymbolRefAttr>(ref)),
             plan.getIdsAttr(), Granularity::local, Goal::local);
    } else if (auto c = dyn_cast<Contract>(op)) {
      if (auto *source = writers.lookup(c.getActsAttr())) {
        bool pairs = c.getActsIndex() == ActsIndex::pair;
        edge(source, &op, c.getActsAttr(), pairs ? Granularity::expert : Granularity::global,
             pairs ? Goal::expert_rows : Goal::shared_rows);
      }
    } else if (auto join = dyn_cast<Join>(op)) {
      for (auto buffer : {join.getSlotsAttr(), join.getSharedOutAttr()}) {
        if (!buffer)
          continue;
        auto *source = writers.lookup(buffer);
        if (!source)
          return op.emitOpError("missing combine producer ") << buffer;
        edge(source, &op, buffer, Granularity::token_row,
             buffer == join.getSlotsAttr() ? Goal::valid_pairs : Goal::valid_tokens);
      }
    }
  }
  return success();
}

class TileEvents : public impl::TileEventsBase<TileEvents> {
public:
  void runOnOperation() override {
    for (auto layer : getOperation().getOps<tile::Layer>())
      if (failed(layer.getOps<tile::Contract>().empty() ? EventsBuilder(layer).run()
                                                        : connect(layer)))
        return signalPassFailure();
  }
};
} // namespace
} // namespace jq
