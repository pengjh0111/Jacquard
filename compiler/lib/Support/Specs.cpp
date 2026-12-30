#include "jq/Support/DeviceInfo.h"
#include "jq/Support/TargetSpec.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
namespace {
struct Reader {
  DictionaryAttr dict;
  std::string path;
  std::string &error;
  void invalid(StringRef key, StringRef reason, Attribute value = {}) const {
    if (!error.empty())
      return;
    llvm::raw_string_ostream out(error);
    out << path << "." << key << ": " << reason;
    if (value)
      out << ", got " << value;
  }
  template <class A> A get(StringRef key) const {
    auto attr = dict ? dict.get(key) : Attribute{};
    auto value = dyn_cast_or_null<A>(attr);
    if (!value)
      invalid(key, attr ? "wrong field type" : "missing field", attr);
    return value;
  }
  Reader child(StringRef key) const {
    return {get<DictionaryAttr>(key), (path + "." + key).str(), error};
  }
  int64_t number(StringRef key, int64_t min = 1) const {
    auto attr = get<IntegerAttr>(key);
    if (!attr || !attr.getType().isInteger(64) || attr.getInt() < min ||
        attr.getInt() > INT32_MAX) {
      invalid(key, "invalid integer", attr);
      return 1;
    }
    return attr.getInt();
  }
  StringRef text(StringRef key, ArrayRef<StringRef> choices = {}) const {
    auto attr = get<StringAttr>(key);
    if (!attr)
      return {};
    auto value = attr.getValue();
    if (value.empty() || (!choices.empty() && !llvm::is_contained(choices, value)))
      invalid(key, "invalid value", attr);
    return value;
  }
  ArrayAttr list(StringRef key) const {
    auto a = get<ArrayAttr>(key);
    if (a && a.empty())
      invalid(key, "empty list", a);
    return a;
  }
  void options(StringRef key, ArrayRef<StringRef> allowed) const {
    llvm::SmallDenseSet<StringRef> used;
    if (auto a = list(key))
      for (auto attr : a) {
        auto s = dyn_cast<StringAttr>(attr);
        if (!s || !llvm::is_contained(allowed, s.getValue()) || !used.insert(s.getValue()).second)
          invalid(key, "unsupported or duplicate entry", attr);
      }
  }
  void range() const {
    auto lo = number("min"), hi = number("max"), step = number("step");
    if (hi < lo || (hi - lo) % step)
      invalid("max", "inconsistent range", dict);
  }
};
llvm::Error result(const std::string &error) {
  if (!error.empty())
    return llvm::createStringError(error);
  return llvm::Error::success();
}
} // namespace
llvm::Error jq::TargetSpec::verify(DictionaryAttr gpu, StringRef path) {
  std::string error;
  Reader r{gpu, path.str(), error};
  r.text("name");
  auto arch = r.text("arch");
  if (auto cc = r.list("compute_capability")) {
    if (cc.size() != 2 || !llvm::all_of(cc, [](Attribute a) {
          auto i = dyn_cast<IntegerAttr>(a);
          return i && i.getType().isInteger(64) && i.getInt() >= 0;
        }))
      r.invalid("compute_capability", "expected major and minor", cc);
    else {
      auto major = cast<IntegerAttr>(cc[0]).getInt(), minor = cast<IntegerAttr>(cc[1]).getInt();
      if (!major || minor > 9)
        r.invalid("compute_capability", "invalid version", cc);
      auto prefix = "sm_" + std::to_string(major) + std::to_string(minor);
      if (arch != prefix && arch != prefix + "a")
        r.invalid("arch", "inconsistent with compute_capability", gpu.get("arch"));
    }
  }
  auto warp = r.child("warp");
  warp.number("lanes");
  auto warps = warp.number("per_block");
  auto mma = r.child("mma");
  for (auto key : {"issue_warps", "drain_warps"})
    if (mma.number(key) > warps)
      mma.invalid(key, "exceeds warp.per_block", mma.dict.get(key));
  auto acc = mma.text("accumulator", {"registers", "tmem"});
  auto tile = mma.child("tile");
  if (auto rows = tile.list("m"))
    for (auto v : rows) {
      auto i = dyn_cast<IntegerAttr>(v);
      if (!i || !i.getType().isInteger(64) || i.getInt() <= 0 || i.getInt() > INT32_MAX)
        tile.invalid("m", "expected positive row counts", v);
    }
  tile.child("n").range();
  tile.number("k_bytes");
  if (auto enc = mma.list("encodings"))
    for (auto [i, v] : llvm::enumerate(enc)) {
      Reader e{dyn_cast<DictionaryAttr>(v), mma.path + ".encodings[" + std::to_string(i) + "]",
               error};
      auto a = e.text("a", {"bf16", "e4m3"}), b = e.text("b", {"bf16", "e4m3"});
      e.text("acc", {"f32"});
      auto scale = e.text("scale", {"none", "software", "hardware"});
      if ((a == "bf16" && b == "bf16") != (scale == "none"))
        e.invalid("scale", "incompatible operands", v);
      if (scale == "hardware") {
        e.number("block");
        e.text("format", {"ue8m0"});
      }
    }
  auto regs = r.child("registers");
  regs.number("per_block");
  if (warps % regs.number("alloc_warps"))
    regs.invalid("alloc_warps", "must divide warp.per_block", regs.dict);
  regs.range();
  auto memory = r.child("memory");
  memory.number("smem");
  if (!memory.number("tmem", 0) && acc == "tmem")
    memory.invalid("tmem", "required for accumulator", memory.dict);
  r.child("barriers").number("named");
  r.options("copy", {"tma", "tma_multicast", "bulk", "cp_async", "prefetch_l2"});
  return result(error);
}
llvm::Error jq::verifyLink(DictionaryAttr attrs, StringRef path) {
  std::string error;
  Reader r{attrs, path.str(), error};
  r.text("name");
  r.options("access", {"bulk_read", "load", "store", "atomic"});
  r.text("addressing", {"symmetric"});
  r.text("publish", {"store_release"});
  return result(error);
}
llvm::Error jq::DeviceInfo::verify() const {
  if (sms <= 0 || ranks <= 0)
    return llvm::createStringError("expected positive --sms and --ranks, got %lld and %lld",
                                   (long long)sms, (long long)ranks);
  return llvm::Error::success();
}
