#include "jq/Dialect/Warp/Warp.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringSwitch.h"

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
    if (field == "callee" || field == "config")
      return ref;
    return FlatSymbolRefAttr::get(renamed(ref.getAttr()));
  }
  if (auto str = llvm::dyn_cast<StringAttr>(attr)) {
    bool identifier =
        llvm::StringSwitch<bool>(field)
            .Cases({"family_name", "sym_name", "expert", "row_tile", "col_tile", "split"}, true)
            .Default(false);
    return identifier ? renamed(str) : str;
  }
  if (auto v = llvm::dyn_cast<tile::VarAttr>(attr))
    return tile::VarAttr::get(ctx, renamed(v.getName()), v.getKind(), v.getValue(),
                              renamed(v.getOf()));
  if (auto rows = llvm::dyn_cast<tile::RowsAttr>(attr))
    return tile::RowsAttr::get(ctx, rows.getKind(),
                               llvm::map_to_vector(rows.getIndices(), renamed));
  if (auto idx = llvm::dyn_cast<tile::IndexAttr>(attr))
    return tile::IndexAttr::get(ctx, idx.getKind(), renamed(idx.getVar()),
                                llvm::dyn_cast_if_present<tile::RowsAttr>(rewrite(idx.getRows())));
  if (auto k = llvm::dyn_cast<tile::KRangeAttr>(attr))
    return tile::KRangeAttr::get(ctx, k.getKind(), renamed(k.getVar()), k.getSize());
  if (auto a = llvm::dyn_cast<warp::ArgAttr>(attr))
    return warp::ArgAttr::get(ctx, a.getKind(), renamed(a.getVar()));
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
  StringRef getDescription() const override { return "Rename task symbols and domain variables"; }
  void runOnOperation() override {
    for (auto layer : getOperation().getOps<tile::Layer>())
      layer.walk([](Operation *op) {
        if (llvm::isa<tile::Layer, warp::Config>(op))
          return;
        auto attrs = op->getAttrDictionary();
        op->setAttrs(llvm::cast<DictionaryAttr>(rewrite(attrs)));
      });
  }
};
} // namespace

void registerTestRename() { PassRegistration<TestRename>(); }
} // namespace jq
