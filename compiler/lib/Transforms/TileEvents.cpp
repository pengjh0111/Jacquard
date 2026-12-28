#include "jq/Dialect/Tile/Tile.h"
#include "jq/Support/IR.h"
#include "jq/Transforms/Passes.h"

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
  return visitDependencies(layer, edge);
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
