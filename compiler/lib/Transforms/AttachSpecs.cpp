#include "jq/Support/Calibration.h"
#include "jq/Support/DeviceInfo.h"
#include "jq/Support/Policy.h"
#include "jq/Support/SpecFiles.h"
#include "jq/Transforms/Passes.h"

using namespace mlir;

namespace jq {
#define GEN_PASS_DEF_ATTACHSPECS
#include "jq/Transforms/Passes.h.inc"

namespace {
class AttachSpecs : public impl::AttachSpecsBase<AttachSpecs> {
public:
  using impl::AttachSpecsBase<AttachSpecs>::AttachSpecsBase;

  void runOnOperation() override {
    if (auto error = attach()) {
      getOperation().emitError() << "jq-attach-specs: " << llvm::toString(std::move(error));
      signalPassFailure();
    }
  }

private:
  llvm::Error attach() {
    if (target.getValue().empty() || device.getValue().empty() || policy.getValue().empty() ||
        ops.getValue().empty())
      return llvm::createStringError("target, device, policy, and ops options are required");

    MLIRContext *context = &getContext();
    auto targetAttrs = readYaml(context, target.getValue());
    if (!targetAttrs)
      return targetAttrs.takeError();
    auto targetSpec = TargetSpec::read(*targetAttrs, target.getValue());
    if (!targetSpec)
      return targetSpec.takeError();

    auto deviceAttrs = readJson(context, device.getValue());
    if (!deviceAttrs)
      return deviceAttrs.takeError();
    auto deviceInfo = DeviceInfo::read(*deviceAttrs, device.getValue());
    if (!deviceInfo)
      return deviceInfo.takeError();
    if (auto error = deviceInfo->verify(*targetSpec, device.getValue()))
      return error;

    auto policyAttrs = readYaml(context, policy.getValue());
    if (!policyAttrs)
      return policyAttrs.takeError();
    auto tuning = Policy::read(*policyAttrs, policy.getValue());
    if (!tuning)
      return tuning.takeError();

    auto registry = readJson(context, ops.getValue());
    if (!registry)
      return registry.takeError();
    auto entries = registry->getAs<ArrayAttr>("ops");
    if (!entries ||
        !llvm::all_of(entries, [](Attribute entry) { return llvm::isa<DictionaryAttr>(entry); }))
      return llvm::createStringError("%s: ops: expected an array of objects",
                                     ops.getValue().c_str());

    auto module = getOperation();
    if (!calibration.getValue().empty()) {
      auto data = loadCalibration(calibration.getValue(), *deviceInfo,
                                  {"stream", "sync", "step", "dispatch"});
      if (!data)
        return data.takeError();
      module->setAttr("jq.calibration", StringAttr::get(context, *data));
    }
    module->setAttr("jq.target", *targetAttrs);
    module->setAttr("jq.device", *deviceAttrs);
    module->setAttr("jq.policy", *policyAttrs);
    module->setAttr("jq.ops", entries);
    return llvm::Error::success();
  }
};
} // namespace
} // namespace jq
