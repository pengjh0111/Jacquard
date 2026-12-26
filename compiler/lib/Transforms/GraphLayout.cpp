#include "jq/Dialect/Graph/Graph.h"
#include "jq/Support/TargetSpec.h"
#include "jq/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

using namespace mlir;

namespace jq {
#define GEN_PASS_DEF_GRAPHLAYOUT
#include "jq/Transforms/Passes.h.inc"

namespace {
class GraphLayout : public impl::GraphLayoutBase<GraphLayout> {
public:
  void runOnOperation() override {
    auto module = getOperation();
    auto target = TargetSpec::read(module->getAttrOfType<DictionaryAttr>("jq.target"), "jq.target");
    if (!target) {
      module.emitError() << "jq-graph-layout: " << llvm::toString(target.takeError());
      return signalPassFailure();
    }
    auto result = module.walk([&](heddle::dynamic_graph::MoeLayer layer) {
      return failed(assignLayouts(layer, target->mma.accRowPairStride)) ? WalkResult::interrupt()
                                                                        : WalkResult::advance();
    });
    if (result.wasInterrupted())
      signalPassFailure();
  }

private:
  static LogicalResult assignLayouts(heddle::dynamic_graph::MoeLayer layer, int64_t group) {
    using namespace heddle::dynamic_graph;
    auto function = layer->getParentOfType<func::FuncOp>();
    if (!function)
      return layer.emitError("jq-graph-layout: expected a layer in func.func");
    auto row = LayoutAttr::get(layer.getContext(), LayoutKind::row_major, std::nullopt);
    auto interleaved = LayoutAttr::get(layer.getContext(), LayoutKind::gate_up_interleave, group);
    for (auto [value, layout] : {std::pair<Value, LayoutAttr>{layer.getRouter(), row},
                                 {layer.getW13(), interleaved},
                                 {layer.getW2(), row},
                                 {layer.getWs13(), interleaved},
                                 {layer.getWs2(), row}}) {
      if (!value)
        continue;
      auto arg = llvm::dyn_cast<BlockArgument>(value);
      if (!arg || arg.getOwner() != &function.front())
        return layer.emitError("jq-graph-layout: expected a weight argument, got ") << value;
      auto original = llvm::cast<WeightType>(value.getType());
      if (original.getLayout() && original.getLayout() != layout)
        return layer.emitError("jq-graph-layout: conflicting weight layout ")
               << original.getLayout();
      arg.setType(WeightType::get(layer.getContext(), original.getShape(),
                                  original.getElementType(), layout));
    }
    function.setType(FunctionType::get(layer.getContext(), function.front().getArgumentTypes(),
                                       function.getResultTypes()));
    return success();
  }
};
} // namespace
} // namespace jq
