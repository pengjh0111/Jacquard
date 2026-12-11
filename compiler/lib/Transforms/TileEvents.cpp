#include "jq/Dialect/Tile/Tile.h"
#include "jq/Support/IR.h"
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
  tile::RowsAttr notify, index;
  llvm::StringRef kind;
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
  tile::RowsAttr rows(llvm::StringRef kind, llvm::ArrayRef<llvm::StringRef> indices) {
    return tile::RowsAttr::get(b.getContext(), kind, llvm::map_to_vector(indices, [&](auto index) {
                                 return b.getStringAttr(index);
                               }));
  }

  int64_t constantExtent(tile::Family family, llvm::ArrayRef<StringAttr> fixed) {
    int64_t extent = 1;
    for (auto entry : family.getDomain()) {
      auto dim = llvm::cast<DictionaryAttr>(entry);
      if (llvm::is_contained(fixed, dim.getAs<StringAttr>("var")))
        continue;
      if (auto size = llvm::dyn_cast<IntegerAttr>(dim.get("extent")))
        extent *= size.getInt();
    }
    return extent;
  }

  std::optional<EventRule> rule(const Access &from, const Access &to) {
    auto source = from.rows ? from.rows.getKind() : llvm::StringRef{};
    auto target = to.rows ? to.rows.getKind() : llvm::StringRef{};
    if (source.empty() && target.empty() && llvm::isa<tile::TopkSelect>(from.operation) &&
        llvm::isa<tile::RoutePlan, tile::Combine>(to.operation))
      return EventRule{{}, {}, {}, "token_tasks", from.taskSize};
    if (source == "dense" && (target == "dense" || llvm::isa<tile::TopkSelect>(to.operation))) {
      auto notify = from.rows;
      std::string size = std::to_string(to.taskSize);
      auto index = to.rows ? to.rows : rows("block_of", {"t", size});
      return EventRule{b.getStringAttr("token_blocks"), notify, index, "const",
                       constantExtent(from.family, from.rows.getIndices())};
    }
    if (source == "csr_slots" && target == "csr_slots") {
      auto notify =
          tile::RowsAttr::get(b.getContext(), "expert", from.rows.getIndices().take_front());
      auto index = tile::RowsAttr::get(b.getContext(), "expert", to.rows.getIndices().take_front());
      return EventRule{layer.getDims().get("E"), notify, index, "per_chain",
                       constantExtent(from.family, from.rows.getIndices())};
    }
    if ((source == "csr_pairs" || source == "shared_rows") &&
        llvm::isa<tile::Combine>(to.operation)) {
      std::string size = std::to_string(to.taskSize);
      auto index = rows("tokens", {"t", size});
      auto notify = tile::RowsAttr::get(
          b.getContext(), source == "csr_pairs" ? "csr_tokens" : "dense", from.rows.getIndices());
      auto tiles = constantExtent(from.family, from.rows.getIndices());
      return EventRule{b.getStringAttr("tokens"),
                       notify,
                       index,
                       "per_pair",
                       source == "csr_pairs" ? tiles : 0,
                       source == "shared_rows" ? tiles : 0};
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
               << (producer.rows ? producer.rows.getKind() : "tokens") << ") -> @"
               << (consumer.family ? consumer.family.getFamilyName() : "plan") << " ("
               << (consumer.rows ? consumer.rows.getKind() : "tokens") << ") on @" << bufferName;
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

class TileEvents : public impl::TileEventsBase<TileEvents> {
public:
  void runOnOperation() override {
    for (auto layer : getOperation().getOps<tile::Layer>())
      if (failed(EventsBuilder(layer).run()))
        return signalPassFailure();
  }
};
} // namespace
} // namespace jq
