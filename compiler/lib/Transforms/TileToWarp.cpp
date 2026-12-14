#include "jq/Dialect/Graph/Graph.h"
#include "jq/Dialect/Tile/Tile.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/CostModel.h"
#include "jq/Support/Derived.h"
#include "jq/Support/IR.h"
#include "jq/Support/OpRegistry.h"
#include "jq/Support/Schema.h"
#include "jq/Transforms/Passes.h"

using namespace mlir;

namespace jq {
#define GEN_PASS_DEF_TILETOWARP
#include "jq/Transforms/Passes.h.inc"

llvm::Error lowerObjects(tile::Layer, const TargetSpec &, const DeviceInfo &, const Policy &,
                         OpRegistry &, const CostModel &);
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
    auto device = DeviceInfo::read(module->getAttrOfType<DictionaryAttr>("jq.device"), "jq.device");
    if (!device)
      return device.takeError();
    auto policy = Policy::read(module->getAttrOfType<DictionaryAttr>("jq.policy"), "jq.policy");
    if (!policy)
      return policy.takeError();
    auto ops = module->getAttrOfType<ArrayAttr>("jq.ops");
    for (auto layer : module.getOps<tile::Layer>()) {
      auto profile = module->getAttrOfType<StringAttr>("jq.calibration");
      if (!profile)
        return llvm::createStringError("missing jq.calibration");
      auto cost = CostModel::parse(profile.getValue());
      if (!cost)
        return cost.takeError();
      OpRegistry registry(ops, targetAttr, *target);
      if (auto error = lowerObjects(layer, *target, *device, *policy, registry, *cost))
        return error;
    }
    return llvm::Error::success();
  }
};
} // namespace
} // namespace jq
