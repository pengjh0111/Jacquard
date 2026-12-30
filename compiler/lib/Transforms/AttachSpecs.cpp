#include "jq/Support/DeviceInfo.h"
#include "jq/Support/SpecFiles.h"
#include "jq/Support/TargetSpec.h"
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
  llvm::Error attach() {
    DeviceInfo info{sms, ranks};
    if (auto err = info.verify())
      return err;
    auto module = getOperation();
    Builder b(&getContext());
    auto attrs = readYaml(&getContext(), gpu.getValue());
    if (!attrs)
      return attrs.takeError();
    if (auto err = TargetSpec::verify(*attrs, gpu.getValue()))
      return err;
    if (info.ranks > 1 && link.getValue().empty())
      return llvm::createStringError("missing --link for --ranks=%d", int(info.ranks));
    if (!link.getValue().empty()) {
      auto l = readYaml(&getContext(), link.getValue());
      if (!l)
        return l.takeError();
      if (auto err = verifyLink(*l, link.getValue()))
        return err;
      module->setAttr("jq.link", *l);
    }
    module->setAttr("jq.gpu", *attrs);
    module->setAttr("jq.sms", b.getI64IntegerAttr(info.sms));
    module->setAttr("jq.ranks", b.getI64IntegerAttr(info.ranks));
    return llvm::Error::success();
  }
};
} // namespace
} // namespace jq
