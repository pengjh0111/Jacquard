#include "jq/Dialect/Graph/Graph.h"
#include "jq/Dialect/Tile/Tile.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/Derived.h"
#include "jq/Support/IR.h"
#include "jq/Support/OpRegistry.h"
#include "jq/Support/Schema.h"
#include "jq/Transforms/Passes.h"

using namespace mlir;

namespace jq {
#define GEN_PASS_DEF_TILETOWARP
#include "jq/Transforms/Passes.h.inc"

llvm::Error lowerObjects(tile::Layer, DictionaryAttr, OpRegistry &);
namespace {
class TileToWarp : public impl::TileToWarpBase<TileToWarp> {
public:
  void runOnOperation() override {
    if (auto error = run()) {
      getOperation().emitError() << "jq-tile-to-warp: " << llvm::toString(std::move(error));
      signalPassFailure();
    }
  }

private:
  llvm::Error run() {
    auto module = getOperation();
    auto targetAttr = module->getAttrOfType<DictionaryAttr>("jq.target");
    auto target = TargetSpec::read(targetAttr, "jq.target");
    if (!target)
      return target.takeError();
    auto schedule = module->getAttrOfType<DictionaryAttr>("jq.schedule");
    if (!schedule || !schedule.getAs<DictionaryAttr>("buckets"))
      return llvm::createStringError("missing jq.schedule from jq-choose-schedule");
    auto ops = module->getAttrOfType<ArrayAttr>("jq.ops");
    for (auto layer : module.getOps<tile::Layer>()) {
      OpRegistry registry(ops, targetAttr, *target);
      if (auto error = lowerObjects(layer, schedule, registry))
        return error;
    }
    return llvm::Error::success();
  }
};
} // namespace
} // namespace jq
