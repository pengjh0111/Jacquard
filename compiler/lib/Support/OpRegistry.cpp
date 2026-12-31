#include "jq/Support/OpRegistry.h"
#include "jq/Support/SpecFiles.h"
using namespace mlir;
using namespace heddle::tileview;
namespace jq {
StringRef encoding(Type t) {
  if (t.isBF16())
    return "bf16";
  if (t.isF32())
    return "f32";
  if (t.isInteger(32))
    return "i32";
  if (isa<Float8E4M3FNType>(t))
    return "e4m3";
  return "unsupported";
}
FailureOr<ArrayAttr> registry(ModuleOp m, StringRef path) {
  auto root = readJson(m.getContext(), path);
  if (!root) {
    m.emitError("ops.json: ") << llvm::toString(root.takeError());
    return failure();
  }
  auto ops = root->getAs<ArrayAttr>("ops");
  if (!ops) {
    m.emitError("missing ops in ") << path;
    return failure();
  }
  for (auto v : ops) {
    auto d = dyn_cast<DictionaryAttr>(v);
    for (auto k : {"action", "input", "output", "from", "to", "header", "cpp", "arch", "transport",
                   "partition", "read", "write"})
      if (!d || !d.getAs<StringAttr>(k)) {
        m.emitError("invalid ") << k << " in " << path;
        return failure();
      }
    for (auto k : {"registers", "rows", "cols", "scratch", "barriers", "arrivals", "slots"})
      if (!d.getAs<IntegerAttr>(k) || integer(d, k) < 0) {
        m.emitError("invalid ") << k << " in " << path;
        return failure();
      }
  }
  return ops;
}
DictionaryAttr selectLeaf(ModuleOp m, ArrayAttr ops, DictionaryAttr tile, Action a, ViewAttr x) {
  TargetSpec gpu(m);
  auto y = view(a.getWrites());
  for (auto d : ops.getAsRange<DictionaryAttr>()) {
    if (string(d, "arch") != string(gpu.gpu, "arch") ||
        string(d, "action") != stringifyKind(a.getKind()) ||
        string(d, "from") != stringifyPlace(x.getPlace()) ||
        string(d, "to") != stringifyPlace(y.getPlace()) ||
        string(d, "input") != encoding(x.getElement()) ||
        string(d, "output") != encoding(y.getElement()) ||
        (integer(d, "rows") && (integer(d, "rows") != integer(tile, "rows") ||
                                integer(d, "cols") != integer(tile, "cols") ||
                                d.get("partition") != tile.get("partition"))))
      continue;
    if (a.getKind() == Kind::mma && view(a.getReads(), 1).getElement() != x.getElement())
      continue;
    if (y.getPlace() == Place::smem) {
      StringRef transport = x.getRows() == x.getStorage() ? "tma" : "cp_async";
      if (string(d, "transport") != transport ||
          !llvm::is_contained(gpu.gpu.getAs<ArrayAttr>("copy"), d.get("transport")))
        continue;
    }
    return d;
  }
  return {};
}
LogicalResult bindLeaves(ModuleOp m, StringRef path) {
  auto list = registry(m, path);
  if (failed(list))
    return failure();
  auto tile = m->getAttrOfType<DictionaryAttr>("jq.tile");
  for (auto a : m.getOps<Action>()) {
    a->removeAttr("leaf");
    if (auto d = selectLeaf(m, *list, tile, a, view(a.getReads())))
      a->setAttr("leaf", d);
  }
  return success();
}
std::string missingLeaf(Action a) {
  auto x = view(a.getReads()), y = view(a.getWrites());
  std::string msg = stringifyKind(a.getKind()).str() + " ";
  auto place = [](Place p) {
    return p == Place::self   ? "hbm<self>"
           : p == Place::peer ? "hbm<peer>"
                              : stringifyPlace(p).str();
  };
  if (a.getKind() == Kind::copy || x.getPlace() == Place::peer || y.getPlace() == Place::peer)
    msg += place(x.getPlace()) + " to " + place(y.getPlace()) + " ";
  msg += encoding((a.getKind() == Kind::encode || a.getKind() == Kind::finish) ? y.getElement()
                                                                               : x.getElement());

  if (auto scale = a->getAttrOfType<StringAttr>("scale"))
    if (scale.getValue() != "none")
      msg += " " + scale.str() + " scale";
  return msg;
}
} // namespace jq
