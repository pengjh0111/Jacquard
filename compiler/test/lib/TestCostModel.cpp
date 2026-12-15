#include "jq/Support/CostModel.h"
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
    auto calibration = module->getAttrOfType<StringAttr>("jq.calibration");
    auto queries = module->getAttrOfType<ArrayAttr>("jq.queries");
    if (!calibration || !queries) {
      module.emitError("expected jq.calibration and jq.queries");
      return signalPassFailure();
    }
    auto model = CostModel::parse(calibration);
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
        if (name == "gap")
          return model->launchGap();
        if (name == "pdl")
          return model->pdlOffset();
        auto [kind, rest] = params.split(' ');
        auto [left, right] = rest.split(' ');
        double a, b;
        if (!left.getAsDouble(a)) {
          if (name == "move")
            return model->move(kind, a);
          if (!right.getAsDouble(b)) {
            if (name == "reduce")
              return model->reduce(kind, a, b);
            if (name == "retention")
              return model->retention(kind, a, b);
            if (name == "share")
              return model->shareRatio(a, b, kind);
          }
        }
        if (name == "first")
          return model->firstPage(params);
        if (name == "hop")
          return model->hop(params);
        if (name == "step")
          return model->stepTime("w13", 1.5, 64, params);
        UnitShape shape{"w13", 32, 1, 64, "stream", 1, true};
        if (name == "unit")
          return model->unitCost(shape);
        if (name == "command")
          return model->commandOverhead(shape);
        if (name == "finish")
          return model->finishCost(shape);
        if (name == "prologue")
          return model->prologueTime(4, "internal", "mma", 8, "distributed");
        if (name == "plan")
          return model->planTime(4, 5, "cost", "merged", true);
        if (name == "dispatch")
          return model->dispatchPenalty(2, 400);
        if (name == "claim")
          return model->claim(true);
        if (name == "ring") {
          auto best = model->selectRing({{64, 8192, 6, 2, 8192}, {128, 16384, 2, 3, 24576}}, 2, 2);
          if (!best)
            return best.takeError();
          return best->depth;
        }
        if (name == "stream") {
          double page;
          if (!params.getAsDouble(page))
            return model->streamRate(page, 114688, 0.625);
        }
        return llvm::createStringError("unknown query %s", words.str().c_str());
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
