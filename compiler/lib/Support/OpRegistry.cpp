#include "jq/Support/OpRegistry.h"
#include "jq/Support/IR.h"

using namespace mlir;

namespace {
Attribute lookup(DictionaryAttr dict, llvm::StringRef path) {
  auto [key, rest] = path.split('.');
  Attribute value = dict ? dict.get(key) : Attribute{};
  if (rest.empty())
    return value;
  return lookup(llvm::dyn_cast_or_null<DictionaryAttr>(value), rest);
}

bool accepts(Attribute domain, Attribute argument) {
  if (auto options = llvm::dyn_cast_or_null<ArrayAttr>(domain))
    return llvm::is_contained(options, argument);
  auto range = llvm::dyn_cast_or_null<DictionaryAttr>(domain);
  auto value = llvm::dyn_cast_or_null<IntegerAttr>(argument);
  if (!range || !value || !range.getAs<IntegerAttr>("min") || !range.getAs<IntegerAttr>("max") ||
      !range.getAs<IntegerAttr>("step"))
    return false;
  auto lo = jq::integer(range, "min"), hi = jq::integer(range, "max"),
       step = jq::integer(range, "step");
  return step > 0 && value.getInt() >= lo && value.getInt() <= hi &&
         (value.getInt() - lo) % step == 0;
}
} // namespace

llvm::Expected<DictionaryAttr> jq::OpRegistry::select(llvm::StringRef op, llvm::StringRef microOp,
                                                      llvm::ArrayRef<NamedAttribute> parameters,
                                                      llvm::ArrayRef<int64_t> templates,
                                                      int64_t topK, int64_t experts,
                                                      llvm::StringRef detail) const {
  if (!entries)
    return llvm::createStringError("jq.ops is missing");
  Builder builder(entries.getContext());
  for (auto item : entries) {
    auto entry = llvm::dyn_cast<DictionaryAttr>(item);
    if (!entry || entry.getAs<StringAttr>("name") != builder.getStringAttr(op))
      continue;
    auto requirements = entry.getAs<DictionaryAttr>("requires");
    auto params = entry.getAs<DictionaryAttr>("params");
    if (!requirements || !params || !entry.getAs<StringAttr>("header") ||
        !entry.getAs<StringAttr>("cpp"))
      return llvm::createStringError("jq.ops: malformed registry entry for %s", op.str().c_str());
    if (!llvm::all_of(requirements, [&](NamedAttribute attr) {
          return lookup(target, attr.getName()) == attr.getValue();
        }))
      continue;
    if (!llvm::all_of(parameters, [&](NamedAttribute attr) {
          return accepts(params.get(attr.getName()), attr.getValue());
        }))
      continue;
    if (!llvm::all_of(templates, [&](int64_t n) {
          return accepts(params.get("N"), builder.getI64IntegerAttr(n));
        }))
      continue;
    auto maxK = entry.getAs<IntegerAttr>("max_k"), maxE = entry.getAs<IntegerAttr>("max_e");
    if ((topK && (!maxK || topK > maxK.getInt())) ||
        (experts && (!maxE || experts > maxE.getInt())))
      continue;
    return entry;
  }
  return llvm::createStringError("no registered op for %s%s", microOp.str().c_str(),
                                 detail.str().c_str());
}
