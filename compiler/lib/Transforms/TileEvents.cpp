#include "jq/Dialect/Tile/Tile.h"
#include "jq/Support/IR.h"
#include "jq/Support/Schema.h"
#include "jq/Transforms/Passes.h"
#include "llvm/ADT/StringMap.h"

using namespace mlir;

namespace jq {
#define GEN_PASS_DEF_TILEEVENTS
#include "jq/Transforms/Passes.h.inc"

namespace {
LogicalResult connect(heddle::tileview::Layer layer) {
  using namespace heddle::tileview;
  if (!layer.getOps<Dep>().empty())
    return layer.emitOpError("dependencies already materialized");
  auto &body = layer.getBody().front();
  OpBuilder b(layer.getContext());
  b.setInsertionPointToEnd(&body);
  auto *ctx = b.getContext();
  llvm::DenseMap<Attribute, Operation *> writers;
  for (auto &op : body) {
    if (auto c = dyn_cast<Contract>(op))
      if (!writers.try_emplace(c.getDestAttr(), &op).second)
        return c.emitOpError("conflicting exclusive writes to ") << c.getDestAttr();
    if (auto s = dyn_cast<heddle::tileview::Select>(op)) {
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
      auto key = isa<Combine>(sink) ? sink : source;
      auto &ref = events[key];
      if (!ref) {
        auto name = b.getStringAttr(("ready_" + symbol(key).getValue()).str());
        createOp<Event>(b, layer.getLoc(),
                        {b.getNamedAttr("sym_name", name), b.getNamedAttr("granularity", unit)});
        ref = FlatSymbolRefAttr::get(name);
      }
      attrs.append("event", ref);
    }
    createOp<Dep>(b, layer.getLoc(), attrs.getAttrs());
  };
  for (auto &op : body) {
    if (auto select = dyn_cast<heddle::tileview::Select>(op)) {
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
    } else if (auto join = dyn_cast<Combine>(op)) {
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
    for (auto layer : getOperation().getOps<heddle::tileview::Layer>())
      if (failed(connect(layer)))
        return signalPassFailure();
  }
};
} // namespace
} // namespace jq
