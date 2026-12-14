#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/CostModel.h"
#include "jq/Support/Derived.h"
#include "jq/Support/Geometry.h"
#include "jq/Transforms/Passes.h"

using namespace mlir;
namespace jq {
#define GEN_PASS_DEF_WARPROLES
#include "jq/Transforms/Passes.h.inc"

namespace {
class WarpRoles : public impl::WarpRolesBase<WarpRoles> {
  void runOnOperation() override {
    if (auto error = assign()) {
      getOperation().emitError("jq-warp-roles: ") << llvm::toString(std::move(error));
      signalPassFailure();
    }
  }
  llvm::Error assign() {
    using namespace warp;
    auto module = getOperation();
    auto target = TargetSpec::read(module->getAttrOfType<DictionaryAttr>("jq.target"), "jq.target");
    if (!target)
      return target.takeError();
    auto p = Policy::read(module->getAttrOfType<DictionaryAttr>("jq.policy"), "jq.policy");
    if (!p)
      return p.takeError();
    auto regs = RegisterBudget::get(*target, *p);
    if (!regs)
      return regs.takeError();
    auto data = module->getAttrOfType<StringAttr>("jq.calibration");
    if (!data)
      return llvm::createStringError("missing jq.calibration");
    auto model = CostModel::parse(data.getValue());
    if (!model)
      return model.takeError();
    Builder b(&getContext());
    for (auto layer : module.getOps<tile::Layer>()) {
      for (auto cfg : layer.getOps<Config>()) {
        if (!cfg.getChoicesAttr().get("batch"))
          return llvm::createStringError("expected object configuration choices");
        auto g = Geometry::read(cfg.getChoicesAttr());
        auto &block = cfg.getBody().front();
        auto projections = llvm::count_if(block.getOps<Opcode>(), [](auto op) {
          return op.getAction() == Action::step || op.getAction() == Action::finish;
        });
        auto variants = model->selectVariants(g.batch, g.width, projections);
        if (!variants)
          return variants.takeError();
        auto widths = b.getDenseI64ArrayAttr(variants->compiled);
        cfg->setAttr("estimated_bytes", b.getI64IntegerAttr(variants->estimatedBytes));
        if (!variants->removed.empty()) {
          auto omitted = b.getDenseI64ArrayAttr(variants->removed);
          cfg->setAttr("omitted", omitted);
          llvm::errs() << "jq-warp-roles: @" << cfg.getSymName() << " dropped intermediate widths "
                       << omitted << "\n";
        }
        for (auto role : block.getOps<Role>()) {
          SmallVector<Attribute> entries;
          role.setRegs(role.getKind() == RoleKind::compute ? regs->computeRegs
                                                           : regs->producerRegs);
          for (auto op : block.getOps<Opcode>()) {
            if (op.getRole() != role.getSymName())
              continue;
            entries.push_back(FlatSymbolRefAttr::get(&getContext(), op.getSymName()));
            if (op.getAction() == Action::step || op.getAction() == Action::finish ||
                (op.getAction() == Action::fill && role.getKind() == RoleKind::act))
              op.setVariantsAttr(widths);
          }
          role.setInterpreterAttr(b.getArrayAttr(entries));
        }
      }
    }
    return llvm::Error::success();
  }
};
} // namespace
} // namespace jq
