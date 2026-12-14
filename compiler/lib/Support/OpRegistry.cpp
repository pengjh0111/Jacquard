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
std::string describe(Attribute value) {
  if (!value)
    return "missing";
  if (auto number = llvm::dyn_cast<IntegerAttr>(value))
    return std::to_string(number.getInt());
  if (auto text = llvm::dyn_cast<StringAttr>(value))
    return text.getValue().str();
  if (auto options = llvm::dyn_cast<ArrayAttr>(value)) {
    std::string result;
    llvm::raw_string_ostream out(result);
    out << "[";
    llvm::interleaveComma(options, out, [&](Attribute a) { out << describe(a); });
    out << "]";
    return result;
  }
  std::string result;
  llvm::raw_string_ostream out(result);
  value.print(out);
  return result;
}
} // namespace

llvm::Expected<DictionaryAttr> jq::OpRegistry::select(llvm::StringRef microOp,
                                                      llvm::ArrayRef<NamedAttribute> parameters,
                                                      llvm::ArrayRef<int64_t> templates,
                                                      int64_t topK, int64_t experts,
                                                      llvm::StringRef detail) const {
  if (!entries)
    return llvm::createStringError("jq.ops is missing");
  Builder b(entries.getContext());
  DictionaryAttr best;
  int64_t priority = 0;
  std::string rejected;
  auto reason = [&](DictionaryAttr entry) -> std::string {
    auto requirements = entry.getAs<DictionaryAttr>("requires");
    auto params = entry.getAs<DictionaryAttr>("params");
    if (!requirements || !params || !entry.getAs<StringAttr>("header") ||
        !entry.getAs<StringAttr>("cpp") || !entry.getAs<ArrayAttr>("template") ||
        !entry.getAs<IntegerAttr>("priority"))
      return "invalid registry fields";
    for (auto req : requirements) {
      auto actual = lookup(target, req.getName());
      if (auto flag = llvm::dyn_cast<BoolAttr>(req.getValue());
          flag && flag.getValue() && !capabilities.has({req.getName().getValue()}))
        return req.getName().getValue().str() + " unavailable or unverified";
      if (actual != req.getValue())
        return req.getName().getValue().str() + "=" + describe(actual) + " requires " +
               describe(req.getValue());
    }
    auto check = [&](llvm::StringRef key, Attribute arg) -> std::string {
      auto domain = params.get(key);
      if (accepts(domain, arg))
        return {};
      return key.str() + "=" + describe(arg) + " not in " + describe(domain);
    };
    for (auto param : parameters)
      if (auto error = check(param.getName(), param.getValue()); !error.empty())
        return error;
    for (auto n : templates)
      if (auto error = check("N", b.getI64IntegerAttr(n)); !error.empty())
        return error;
    for (auto [key, n] : {std::pair{"max_k", topK}, std::pair{"max_e", experts}}) {
      auto max = entry.getAs<IntegerAttr>(key);
      if (n && (!max || n > max.getInt()))
        return std::to_string(n) + " exceeds " + key + "=" + describe(max);
    }
    return {};
  };
  for (auto item : entries) {
    auto entry = llvm::dyn_cast<DictionaryAttr>(item);
    if (!entry || entry.getAs<StringAttr>("implements") != b.getStringAttr(microOp))
      continue;
    if (!entry.getAs<StringAttr>("name"))
      return llvm::createStringError("jq.ops: missing name for %s", microOp.str().c_str());
    auto name = string(entry, "name");
    if (auto error = reason(entry); !error.empty()) {
      if (!rejected.empty())
        rejected += "; ";
      rejected += name.str() + ": " + error;
      continue;
    }
    auto rank = integer(entry, "priority");
    if (!best || rank > priority || (rank == priority && name < string(best, "name"))) {
      best = entry;
      priority = rank;
    }
  }
  if (best)
    return best;
  return llvm::createStringError("no registered op for %s%s: %s", microOp.str().c_str(),
                                 detail.str().c_str(),
                                 rejected.empty() ? "no implementation" : rejected.c_str());
}
