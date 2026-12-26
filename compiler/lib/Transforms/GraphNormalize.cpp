#include "jq/Dialect/Graph/Graph.h"
#include "jq/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"

using namespace mlir;

namespace jq {
#define GEN_PASS_DEF_GRAPHNORMALIZE
#include "jq/Transforms/Passes.h.inc"

namespace {
class GraphNormalize : public impl::GraphNormalizeBase<GraphNormalize> {
public:
  void runOnOperation() override {
    for (auto function : getOperation().getOps<func::FuncOp>())
      if (failed(normalize(function)))
        return signalPassFailure();
  }

private:
  static LogicalResult normalize(func::FuncOp function) {
    using namespace heddle::dynamic_graph;
    auto unsupported = [](Operation *op) -> LogicalResult {
      return op->emitError() << "jq-graph-normalize: unsupported pattern at " << op->getName();
    };
    if (!llvm::hasSingleElement(function.getBody()))
      return unsupported(function);

    Block &entry = function.front();
    MoeLayer layer;
    MoeExperts experts;
    RouterTopk router;
    for (auto &op : entry) {
      if (auto current = llvm::dyn_cast<MoeLayer>(op); current && !layer && !experts && !router)
        layer = current;
      else if (auto current = llvm::dyn_cast<MoeExperts>(op); current && !experts && !layer)
        experts = current;
      else if (auto current = llvm::dyn_cast<RouterTopk>(op);
               current && !router && !layer && !experts)
        router = current;
      else if (!llvm::isa<func::ReturnOp>(op))
        return unsupported(&op);
    }
    if (layer)
      return success();
    if (!experts)
      return unsupported(function);

    auto isArgument = [&entry](Value value) {
      auto argument = llvm::dyn_cast<BlockArgument>(value);
      return argument && argument.getOwner() == &entry;
    };
    if (router) {
      if (experts.getIds() != router.getIds() || experts.getWeights() != router.getWeights() ||
          experts.getX() != router.getX())
        return unsupported(experts);
    } else if (!isArgument(experts.getIds()) || !isArgument(experts.getWeights())) {
      return unsupported(experts);
    }

    // Put the normalized op at the producer so replacement results dominate every use.
    OpBuilder builder(router ? router.getOperation() : experts.getOperation());
    OperationState state(experts.getLoc(), MoeLayer::getOperationName());
    state.addOperands(experts.getX());
    if (router)
      state.addOperands(router.getRouter());
    else
      state.addOperands({experts.getIds(), experts.getWeights()});
    state.addOperands({experts.getW13(), experts.getW2()});
    bool shared = static_cast<bool>(experts.getWs13());
    if (shared)
      state.addOperands({experts.getWs13(), experts.getWs2()});
    state.addTypes(experts.getOut().getType());
    if (router)
      state.addTypes(router->getResultTypes());
    state.addAttribute("operandSegmentSizes",
                       builder.getDenseI32ArrayAttr({1, router ? 1 : 0, router ? 0 : 1,
                                                     router ? 0 : 1, 1, 1, shared, shared}));
    state.addAttribute("activation", experts.getActivationAttr());
    auto ids = llvm::cast<RankedTensorType>(experts.getIds().getType());
    auto routing =
        router ? RoutingAttr::get(builder.getContext(), Mode::internal, router.getTopK(),
                                  router.getScore(), router.getRenorm(), router.getLogitsType())
               : RoutingAttr::get(builder.getContext(), Mode::external, ids.getDimSize(1),
                                  std::nullopt, std::nullopt, Type{});
    state.addAttribute("routing", routing);
    Operation *normalized = builder.create(state);
    experts.getOut().replaceAllUsesWith(normalized->getResult(0));
    experts.erase();
    if (router) {
      router.getIds().replaceAllUsesWith(normalized->getResult(1));
      router.getWeights().replaceAllUsesWith(normalized->getResult(2));
      router.erase();
    }
    return success();
  }
};
} // namespace
} // namespace jq
