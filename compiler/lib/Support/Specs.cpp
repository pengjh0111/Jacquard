#include "jq/Support/DeviceInfo.h"
#include "jq/Support/Policy.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cctype>
#include <functional>

using namespace jq;
using namespace mlir;

namespace {
class Reader {
public:
  Reader(DictionaryAttr attrs, llvm::StringRef source)
      : attrs(attrs), path(source), error(message) {
    if (!attrs)
      report("", "expected a mapping", {});
  }

  Reader child(llvm::StringRef key) {
    auto dict = get<DictionaryAttr>(key, "mapping");
    return Reader(dict, fullPath(key), error);
  }

  Reader child(llvm::StringRef key, size_t index, Attribute value) {
    auto dict = llvm::dyn_cast<DictionaryAttr>(value);
    auto name = (llvm::Twine(key) + "[" + llvm::Twine(index) + "]").str();
    if (!dict)
      report(name, "expected mapping", value);
    return Reader(dict, fullPath(name), error);
  }

  bool has(llvm::StringRef key) const { return attrs && attrs.get(key); }

  int64_t number(llvm::StringRef key, int64_t minimum = 1) {
    auto attr = get<IntegerAttr>(key, "integer");
    return integer(key, attr, minimum);
  }

  int64_t threshold(StringRef key) {
    auto value = attr(key);
    if (auto f = dyn_cast_or_null<FloatAttr>(value)) {
      double v = f.getValueAsDouble();
      if (v >= 0 && v <= 1)
        return int64_t(v * 65536 + 0.5);
    } else if (auto i = dyn_cast_or_null<IntegerAttr>(value)) {
      if (i.getInt() >= 0 && i.getInt() <= 1)
        return i.getInt() * 65536;
    }
    report(key, "expected threshold in [0,1]", value);
    return 0;
  }

  bool boolean(llvm::StringRef key) {
    auto attr = get<BoolAttr>(key, "boolean");
    return attr && attr.getValue();
  }

  std::string text(llvm::StringRef key, llvm::ArrayRef<llvm::StringRef> choices = {}) {
    auto attr = get<StringAttr>(key, "string");
    if (attr && (attr.getValue().empty() ||
                 (!choices.empty() && !llvm::is_contained(choices, attr.getValue()))))
      report(key, "unsupported string", attr);
    return attr ? attr.str() : std::string{};
  }

  ArrayAttr array(llvm::StringRef key) {
    auto attr = get<ArrayAttr>(key, "array");
    if (attr && attr.empty())
      report(key, "expected a nonempty array", attr);
    return attr;
  }

  std::vector<int64_t> numbers(llvm::StringRef key, int64_t minimum = 1) {
    std::vector<int64_t> values;
    if (auto attr = array(key))
      for (auto value : attr)
        values.push_back(integer(key, value, minimum));
    return values;
  }

  std::vector<int64_t> widths() {
    if (llvm::isa_and_nonnull<ArrayAttr>(attr("widths")))
      return numbers("widths");
    text("widths", {"auto"});
    return {};
  }
  std::vector<int64_t> series(StringRef key) {
    if (llvm::isa_and_nonnull<ArrayAttr>(attr(key)))
      return numbers(key);
    return {number(key)};
  }
  std::vector<bool> choices(StringRef key, bool order) {
    std::vector<bool> flags;
    auto read = [&](Attribute value) {
      if (order) {
        auto text = dyn_cast_or_null<StringAttr>(value);
        if (!text || (text.getValue() != "spatial" && text.getValue() != "temporal"))
          report(key, "expected spatial or temporal", value);
        flags.push_back(text && text.getValue() == "temporal");
      } else {
        auto flag = dyn_cast_or_null<BoolAttr>(value);
        if (!flag)
          report(key, "expected boolean", value);
        flags.push_back(flag && flag.getValue());
      }
    };
    if (auto list = dyn_cast_or_null<ArrayAttr>(attr(key))) {
      for (auto v : list)
        read(v);
      check(!flags.empty(), key, "expected a nonempty array");
    } else
      read(attr(key));
    return flags;
  }
  ComputeCapability capability() {
    auto values = numbers("compute_capability", 0);
    if (values.size() != 2) {
      report("compute_capability", "expected [major, minor]", attr("compute_capability"));
      return {};
    }
    return {values[0], values[1]};
  }

  DiscreteRange range(llvm::StringRef key) {
    auto sub = child(key);
    DiscreteRange range{sub.number("min"), sub.number("max"), sub.number("step")};
    if (range.max < range.min || (range.step > 0 && (range.max - range.min) % range.step != 0))
      report(key, "invalid discrete range", attr(key));
    return range;
  }

  void check(bool condition, llvm::StringRef key, llvm::StringRef why) {
    if (!condition)
      report(key, why, attr(key));
  }

  template <typename T> llvm::Expected<T> finish(T result) {
    if (!error.empty())
      return llvm::createStringError("%s", error.c_str());
    return result;
  }

private:
  Reader(DictionaryAttr attrs, std::string path, std::string &error)
      : attrs(attrs), path(std::move(path)), error(error) {}

  Attribute attr(llvm::StringRef key) const { return attrs ? attrs.get(key) : Attribute{}; }

  std::string fullPath(llvm::StringRef key) const {
    return key.empty() ? path : (llvm::Twine(path) + ": " + key).str();
  }

  void report(llvm::StringRef key, llvm::StringRef why, Attribute value) {
    if (!error.empty())
      return;
    llvm::raw_string_ostream out(error);
    out << fullPath(key) << ": " << why;
    if (value)
      out << ", got " << value;
  }

  template <typename T> T get(llvm::StringRef key, llvm::StringRef type) {
    auto value = attr(key);
    auto typed = llvm::dyn_cast_or_null<T>(value);
    if (!typed)
      report(key, value ? (llvm::Twine("expected ") + type).str() : "missing required key", value);
    return typed;
  }

  int64_t integer(llvm::StringRef key, Attribute value, int64_t minimum) {
    if (auto integer = llvm::dyn_cast_or_null<IntegerAttr>(value);
        integer && !llvm::isa<BoolAttr>(integer) && integer.getValue().isSignedIntN(64) &&
        integer.getInt() >= minimum)
      return integer.getInt();
    report(key, (llvm::Twine("expected integer >= ") + llvm::Twine(minimum)).str(), value);
    return 0;
  }

  DictionaryAttr attrs;
  std::string path;
  std::string message;
  std::string &error;
};
} // namespace

llvm::Expected<TargetSpec> TargetSpec::read(DictionaryAttr attrs, llvm::StringRef source) {
  Reader root(attrs, source);
  TargetSpec spec{};
  spec.name = root.text("name");
  spec.nvccArch = root.text("nvcc_arch");
  spec.capability = root.capability();
  auto mma = root.child("mma");
  spec.mma.family = mma.text("family", {"warpgroup_async", "warp_sync"});
  spec.mma.m = mma.number("m");
  spec.mma.kBytes = mma.number("k_bytes");
  spec.mma.n = mma.range("n");
  spec.mma.accRowPairStride = mma.number("acc_row_pair_stride");
  if (auto sources = mma.array("operand_sources")) {
    for (auto sourceAttr : sources) {
      auto operand = llvm::dyn_cast<StringAttr>(sourceAttr);
      llvm::StringRef name = operand ? operand.getValue() : "";
      mma.check(name == "ss" || name == "rs" || name == "rr", "operand_sources",
                "invalid operand source");
      spec.mma.operandSources.push_back(name.str());
    }
  }
  if (auto kinds = mma.array("kinds")) {
    for (auto [index, entry] : llvm::enumerate(kinds)) {
      auto kind = mma.child("kinds", index, entry);
      spec.mma.kinds.push_back({kind.text("a", {"bf16", "f16", "e4m3", "e5m2"}),
                                kind.text("b", {"bf16", "f16", "e4m3", "e5m2"}),
                                kind.text("acc", {"f32"})});
    }
  }
  auto copy = root.child("copy");
  auto sources = root.child("provenance");
  auto leaf = [&](llvm::StringRef key, bool value = true) {
    auto item = sources.child(key);
    auto evidence = item.text("source");
    auto status = item.text("status", {"verified", "documented", "unverified"});
    item.check(status != "verified" || ((llvm::StringRef(evidence).starts_with("reports/") ||
                                         llvm::StringRef(evidence).starts_with("tests/")) &&
                                        evidence.find("..") == std::string::npos),
               "source", "verified capability requires repository evidence");
    if (value && status != "unverified")
      spec.enabled.insert(key.str());
  };
  for (auto field : {"family", "m", "k_bytes", "n.min", "n.max", "n.step", "acc_row_pair_stride",
                     "operand_sources", "kinds"})
    leaf((llvm::Twine("mma.") + field).str());
  for (auto key :
       {"tma", "tma_multicast", "bulk", "cp_async", "bulk_prefetch_l2", "cache_hint", "st_async"})
    leaf((llvm::Twine("copy.") + key).str(), copy.boolean(key));
  copy.check(!copy.boolean("tma_multicast") || copy.boolean("tma"), "tma_multicast",
             "requires copy.tma");
  auto cluster = root.child("cluster");
  spec.clusterPortable = cluster.number("max_portable");
  spec.clusterMax = cluster.number("max_nonportable");
  cluster.check(spec.clusterMax >= spec.clusterPortable, "max_nonportable", "below portable limit");
  leaf("cluster.max_portable", spec.clusterPortable > 1);
  leaf("cluster.max_nonportable", spec.clusterMax > 1);
  leaf("cluster.dsmem", cluster.boolean("dsmem"));
  leaf("sync.remote_arrive", root.child("sync").boolean("remote_arrive"));
  leaf("launch.pdl", root.child("launch").boolean("pdl"));
  auto regs = root.child("regs");
  spec.regs.filePerSm = regs.number("file_per_sm");
  spec.regs.maxPerThread = regs.number("max_per_thread");
  spec.regs.allocStep = regs.number("alloc_step");
  if (regs.has("realloc")) {
    spec.regs.realloc = regs.range("realloc");
    for (auto key : {"regs.realloc.min", "regs.realloc.max", "regs.realloc.step"})
      leaf(key);
    if (spec.has({"regs.realloc.min"}) && spec.has({"regs.realloc.max"}) &&
        spec.has({"regs.realloc.step"}))
      spec.enabled.insert("regs.realloc");
  }
  leaf("smem.per_cta_max");
  leaf("threads.per_cta_max");
  spec.smemPerCtaMax = root.child("smem").number("per_cta_max");
  spec.threadsPerCtaMax = root.child("threads").number("per_cta_max");
  for (auto field : {"mma.family", "mma.m", "mma.k_bytes", "mma.n.min", "mma.n.max", "mma.n.step",
                     "mma.acc_row_pair_stride", "mma.operand_sources", "mma.kinds",
                     "smem.per_cta_max", "threads.per_cta_max"})
    root.check(spec.has({field}), field, "required capability is unverified");
  return root.finish(std::move(spec));
}

llvm::Expected<DeviceInfo> DeviceInfo::read(DictionaryAttr attrs, llvm::StringRef source) {
  Reader root(attrs, source);
  DeviceInfo device{root.capability(), root.number("num_sms"), root.number("smem_per_block_optin"),
                    root.number("l2_bytes"), root.number("regs_per_sm")};
  device.name = root.text("name");
  device.driverVersion = root.text("driver_version");
  device.smClockKHz = root.number("sm_clock_khz");
  device.memClockKHz = root.number("mem_clock_khz");
  device.cooperative = root.boolean("cooperative_launch");
  auto capacity = root.child("max_active_clusters");
  if (attrs)
    if (auto map = attrs.getAs<DictionaryAttr>("max_active_clusters"))
      for (auto entry : map) {
        auto key = entry.getName().getValue();
        int64_t size;
        if (key.getAsInteger(10, size) || size <= 0 || !llvm::isPowerOf2_64(size)) {
          capacity.check(false, key, "expected a power-of-two cluster size");
          break;
        }
        device.maxActiveClusters[size] = capacity.number(key, 0);
      }
  capacity.check(device.maxActiveClusters.contains(1), "1", "missing single-CTA capacity");
  return root.finish(device);
}

llvm::Error DeviceInfo::verify(const TargetSpec &target, llvm::StringRef source) const {
  if (capability != target.capability)
    return llvm::createStringError(
        "%s: compute_capability=[%lld, %lld] does not match target [%lld, %lld]",
        source.str().c_str(), (long long)capability[0], (long long)capability[1],
        (long long)target.capability[0], (long long)target.capability[1]);
  if (regsPerSm != target.regs.filePerSm)
    return llvm::createStringError(
        "%s: regs_per_sm=%lld does not match target regs.file_per_sm=%lld", source.str().c_str(),
        (long long)regsPerSm, (long long)target.regs.filePerSm);
  if (!cooperative)
    return llvm::createStringError("%s: cooperative_launch=false", source.str().c_str());
  if (smemPerBlockOptin > target.smemPerCtaMax)
    return llvm::createStringError("%s: smem_per_block_optin=%lld exceeds target limit %lld",
                                   source.str().c_str(), (long long)smemPerBlockOptin,
                                   (long long)target.smemPerCtaMax);
  for (auto [size, count] : maxActiveClusters)
    if (size > target.clusterMax || count > numSms / size || (size == 1 && count != numSms))
      return llvm::createStringError(
          "%s: invalid max_active_clusters[%lld]=%lld for %lld SMs and cluster limit %lld",
          source.str().c_str(), (long long)size, (long long)count, (long long)numSms,
          (long long)target.clusterMax);
  return llvm::Error::success();
}

llvm::Expected<Policy> Policy::read(DictionaryAttr attrs, llvm::StringRef source) {
  Reader root(attrs, source);
  Policy policy{};
  auto tile = root.child("tile");
  policy.tile = {tile.number("bk_bytes")};
  auto router = root.child("router");
  auto prologue = root.child("prologue").child("router");
  policy.router = {router.number("max_splits"), router.number("gemv_max_tokens", 0),
                   prologue.number("splits", 0), prologue.text("form", {"auto", "gemv", "mma"})};
  auto ring = root.child("ring");
  policy.ring = {ring.numbers("page_k"), ring.number("min_depth"), ring.series("act_depth")};
  auto kernel = root.child("kernel");
  policy.widths = kernel.widths();
  policy.fit = root.child("runtime").text("blocks", {"uniform", "fit"}) == "fit";
  policy.pair = kernel.number("pair", 0);
  kernel.check(policy.pair <= 2, "pair", "expected automatic (0), 1 or 2");
  policy.depth = kernel.number("depth", 0);
  auto act = kernel.child("act");
  policy.actWarps = act.number("warps");
  act.check(policy.actWarps <= 2, "warps", "expected one or two activation warps");
  auto mode = act.child("mode");
  policy.residentUp = mode.text("w13", {"stream", "resident"}) == "resident";
  policy.residentDown = mode.text("w2", {"stream", "resident"}) == "resident";
  policy.mmaInflight = kernel.number("mma_inflight");
  kernel.check(policy.mmaInflight <= 2, "mma_inflight", "expected 1 or 2");
  ring.check(llvm::any_of(policy.ring.actDepth, [&](int64_t d) { return d > policy.mmaInflight; }),
             "act_depth", "must exceed kernel.mma_inflight");
  auto select = root.child("select");
  policy.select = {select.number("replicate_max_tokens", 0), select.number("task_tokens")};
  auto states = root.child("states");
  policy.states = states.series("per_wg");
  states.check(llvm::all_of(policy.states, [](auto n) { return n == 1 || n == 2; }), "per_wg",
               "expected one or two states");
  auto fixup = root.child("fixup");
  policy.snapCta = fixup.threshold("sigma_cta");
  policy.snapCluster = fixup.threshold("sigma_cluster");
  policy.snapGlobal = fixup.threshold("sigma_global");
  auto cuts = root.child("cuts");
  policy.receiveSlots = cuts.number("receive_slots", 0);
  cuts.check(policy.receiveSlots <= 1, "receive_slots", "expected zero or one per group");
  policy.pushMax = fixup.number("push_max_bytes", 0);
  fixup.check(policy.pushMax <= INT32_MAX, "push_max_bytes", "exceeds signed byte count");
  policy.temporal = root.child("sharing").choices("order", true);
  auto prefix = root.child("prefix");
  policy.prefixPages = prefix.number("pages", 0);
  policy.prefixRing = prefix.choices("ring", false);
  prefix.check(policy.prefixPages <= UINT16_MAX, "pages", "exceeds command range");
  policy.clusterSize = root.child("cluster").number("size");
  policy.pairMin = root.child("act").number("pair_min_n");
  auto warps = root.child("warps");
  policy.warps = {warps.number("compute_wgs"), warps.number("producer_regs"),
                  warps.number("compute_reserve_regs", 0)};
  auto align = root.child("align");
  policy.align = {align.number("smem"), align.number("workspace")};
  align.check(llvm::isPowerOf2_64(policy.align.smem), "smem", "expected power of two");
  align.check(llvm::isPowerOf2_64(policy.align.workspace), "workspace", "expected power of two");
  policy.combineBlock = root.child("combine").number("token_block");
  policy.timeoutMs = root.child("debug").number("timeout_ms");
  policy.recordsPerWarp = root.child("trace").number("records_per_warp");
  return root.finish(std::move(policy));
}

std::string DeviceInfo::key() const {
  std::string key;
  bool space = false;
  for (unsigned char c : name) {
    if (!std::isalnum(c)) {
      space = !key.empty();
      continue;
    }
    if (space)
      key += '-';
    key += std::tolower(c);
    space = false;
  }
  return key + "-cc" + std::to_string(capability[0]) + std::to_string(capability[1]) + "-sm" +
         std::to_string(numSms) + "-mem" + std::to_string(memClockKHz / 1000);
}
