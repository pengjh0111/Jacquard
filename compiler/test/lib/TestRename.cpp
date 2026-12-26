#include "jq/Dialect/Warp/Warp.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
namespace jq {
namespace {
StringAttr renamed(StringAttr name) {
  if (!name || name.getValue().starts_with("QQ"))
    return name;
  return StringAttr::get(name.getContext(), ("QQ" + name.getValue() + "QQ").str());
}

Attribute rewrite(Attribute attr, StringRef field = {}) {
  if (!attr)
    return {};
  auto *ctx = attr.getContext();
  if (auto ref = llvm::dyn_cast<FlatSymbolRefAttr>(attr)) {
    if (field == "impl" || field == "config")
      return ref;
    return FlatSymbolRefAttr::get(renamed(ref.getAttr()));
  }
  if (auto name = dyn_cast<StringAttr>(attr))
    return field == "sym_name" ? renamed(name) : name;
  if (auto array = llvm::dyn_cast<ArrayAttr>(attr))
    return ArrayAttr::get(ctx,
                          llvm::map_to_vector(array, [](Attribute item) { return rewrite(item); }));
  if (auto dict = llvm::dyn_cast<DictionaryAttr>(attr)) {
    NamedAttrList attrs;
    for (auto item : dict)
      attrs.append(item.getName(), rewrite(item.getValue(), item.getName()));
    return attrs.getDictionary(ctx);
  }
  return attr;
}

class TestRename : public PassWrapper<TestRename, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestRename)
  StringRef getArgument() const override { return "jq-test-rename"; }
  StringRef getDescription() const override {
    return "Rename program objects and all symbol references";
  }
  void runOnOperation() override {
    for (auto layer : getOperation().getOps<heddle::tileview::Layer>())
      layer.walk([](Operation *op) {
        if (llvm::isa<heddle::tileview::Layer, heddle::warp::Config>(op))
          return;
        auto attrs = op->getAttrDictionary();
        op->setAttrs(llvm::cast<DictionaryAttr>(rewrite(attrs)));
      });
  }
};
} // namespace

void registerTestRename() { PassRegistration<TestRename>(); }
} // namespace jq
