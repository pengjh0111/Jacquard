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
static bool sharedProjection(Action a) {
  if (a.getKind() == Kind::combine)
    return a.getReads().size() > 3;
  if (a.getKind() == Kind::finish)
    return view(a.getWrites()).getRows() == Rows::token;
  return false;
}
LogicalResult bindLeaves(ModuleOp m, StringRef path) {
  auto manifest = readJson(m.getContext(), path);
  if (!manifest)
    return m.emitError("jq-check-schedule: ") << llvm::toString(manifest.takeError());
  auto ops = manifest->getAs<ArrayAttr>("ops");
  if (!ops)
    return m.emitError("jq-check-schedule: missing ops in ") << path;
  auto tile = m->getAttrOfType<DictionaryAttr>("jq.tile");
  TargetSpec gpu(m);
  for (auto a : m.getOps<Action>()) {
    a->removeAttr("leaf");
    auto x = view(a.getReads()), y = view(a.getWrites());
    auto split = a->getAttrOfType<IntegerAttr>("split");
    for (auto attr : ops) {
      auto d = dyn_cast<DictionaryAttr>(attr);
      auto shape = d ? d.getAs<ArrayAttr>("tile") : ArrayAttr{};
      if (!shape || shape.size() != 2 || !isa<IntegerAttr>(shape[0]) || !isa<IntegerAttr>(shape[1]))
        return m.emitError("jq-check-schedule: invalid tile in ") << path;
      for (auto k : {"action", "input", "output", "arch", "from", "to", "header", "cpp", "copy"})
        if (!d.getAs<StringAttr>(k))
          return m.emitError("jq-check-schedule: invalid field ") << k << " in " << path;
      for (auto k : {"registers", "groups", "split"})
        if (!d.getAs<IntegerAttr>(k) || integer(d, k) < 1)
          return m.emitError("jq-check-schedule: invalid field ") << k << " in " << path;
      if (string(d, "action") != stringifyKind(a.getKind()) ||
          string(d, "arch") != string(gpu.gpu, "arch") ||
          string(d, "input") != encoding(x.getElement()) ||
          string(d, "output") != encoding(y.getElement()) ||
          string(d, "from") != stringifyPlace(x.getPlace()) ||
          string(d, "to") != stringifyPlace(y.getPlace()) ||
          integer(d, "split") != (split ? split.getInt() : 1) ||
          integer(d, "groups") != integer(tile, "groups") ||
          cast<IntegerAttr>(shape[0]).getInt() != integer(tile, "rows") ||
          cast<IntegerAttr>(shape[1]).getInt() != integer(tile, "cols"))
        continue;
      if (!d.getAs<BoolAttr>("shared") ||
          d.getAs<BoolAttr>("shared").getValue() != sharedProjection(a))
        continue;
      if (!string(d, "copy").empty() &&
          !llvm::is_contained(gpu.gpu.getAs<ArrayAttr>("copy"), d.get("copy")))
        continue;
      if (a.getKind() == Kind::mma && view(a.getReads(), 1).getElement() != x.getElement())
        continue;
      a->setAttr("leaf", d);
      break;
    }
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
  if (sharedProjection(a))
    msg += " shared";
  if (auto scale = a->getAttrOfType<StringAttr>("scale"))
    if (scale.getValue() != "none")
      msg += " " + scale.str() + " scale";
  return msg;
}
} // namespace jq
