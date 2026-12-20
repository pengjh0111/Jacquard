#include "jq/Support/CostModel.h"
#include "jq/Support/DeviceInfo.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/FormatVariadic.h"

using namespace mlir;
namespace jq {
namespace {
struct TestCostModel : PassWrapper<TestCostModel, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestCostModel)
  StringRef getArgument() const override { return "jq-test-cost-model"; }
  StringRef getDescription() const override { return "Evaluate calibration queries"; }
  void runOnOperation() override {
    auto module = getOperation();
    auto calibration = module->getAttrOfType<StringAttr>("jq.calibration_path");
    auto queries = module->getAttrOfType<ArrayAttr>("jq.queries");
    if (!calibration || !queries) {
      module.emitError("expected jq.calibration and jq.queries");
      return signalPassFailure();
    }
    auto device = DeviceInfo::read(module->getAttrOfType<DictionaryAttr>("jq.device"), "jq.device");
    if (!device) {
      module.emitError(llvm::toString(device.takeError()));
      return signalPassFailure();
    }
    auto model = CostModel::read(calibration, *device);
    auto fail = [&](llvm::Error e) {
      module.emitError(llvm::toString(std::move(e)));
      signalPassFailure();
    };
    if (!model)
      return fail(model.takeError());
    for (auto q : queries) {
      auto words = cast<StringAttr>(q).getValue();
      auto [name, params] = words.split(' ');
      auto eval = [&]() -> llvm::Expected<double> {
        if (name == "opening")
          return model->opening(2048, 128, 8, true, false, 1, 4);
        if (name == "dispatch")
          return model->dispatchEntry(2);
        SmallVector<double> coords;
        while (!params.empty()) {
          auto pair = params.split(' ');
          double n;
          if (pair.first.getAsDouble(n))
            return llvm::createStringError("invalid coordinate");
          coords.push_back(n);
          params = pair.second;
        }
        return model->query(name, coords);
      };
      auto result = eval();
      if (!result)
        return fail(result.takeError());
      llvm::outs() << llvm::formatv("{0} = {1:F2}\n", words, *result);
    }
  }
};
} // namespace
void registerTestCostModel() { PassRegistration<TestCostModel>(); }
} // namespace jq
