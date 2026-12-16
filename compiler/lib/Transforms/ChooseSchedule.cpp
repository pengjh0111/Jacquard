#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/CostModel.h"
#include "jq/Support/Derived.h"
#include "jq/Support/OpRegistry.h"
#include "jq/Support/RuntimeTables.h"
#include "jq/Support/ScheduleFile.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/FormatVariadic.h"

#include "jq/Transforms/Passes.h"
using namespace mlir;
namespace jq {

#define GEN_PASS_DEF_CHOOSESCHEDULE
#include "jq/Transforms/Passes.h.inc"
DictionaryAttr Schedule::attr(Builder &b) const {
  return b.getDictionaryAttr({
      b.getNamedAttr("placement", b.getStringAttr(placement)),
      b.getNamedAttr("workers", b.getI64IntegerAttr(workers)),
      b.getNamedAttr("owners", b.getDenseI64ArrayAttr(owners)),
      b.getNamedAttr("prefixOwners", b.getDenseI64ArrayAttr(prefixOwners)),
      b.getNamedAttr("receive", b.getBoolAttr(receive)),
      b.getNamedAttr("cache", b.getDenseI64ArrayAttr(cache)),
      b.getNamedAttr("claims", b.getBoolAttr(claims)),
      b.getNamedAttr("phiUp", b.getI64IntegerAttr(phiUp)),
      b.getNamedAttr("phiDown", b.getI64IntegerAttr(phiDown)),
      b.getNamedAttr("lookahead", b.getI64IntegerAttr(lookahead)),
      b.getNamedAttr("merged", b.getBoolAttr(merged)),
      b.getNamedAttr("costRule", b.getBoolAttr(costRule)),
      b.getNamedAttr("channels", b.getI64IntegerAttr(channels)),
      b.getNamedAttr("prices", b.getDenseI64ArrayAttr(prices)),
      b.getNamedAttr("chargesNs", b.getDenseI64ArrayAttr(chargesNs)),
      b.getNamedAttr("readyNs", b.getDenseI64ArrayAttr(readyNs)),
      b.getNamedAttr("loads", b.getDenseI64ArrayAttr(loads)),
      b.getNamedAttr("countDesc", b.getBoolAttr(countDesc)),
      b.getNamedAttr("fit", b.getBoolAttr(fit)),
      b.getNamedAttr("widths", b.getDenseI64ArrayAttr(widths)),
      b.getNamedAttr("batch", b.getI64IntegerAttr(batch)),
      b.getNamedAttr("groups", b.getI64IntegerAttr(groups)),
      b.getNamedAttr("grid", b.getI64IntegerAttr(grid)),
      b.getNamedAttr("cluster", b.getI64IntegerAttr(cluster)),
      b.getNamedAttr("m", b.getI64IntegerAttr(m)),
      b.getNamedAttr("states", b.getI64IntegerAttr(states)),
      b.getNamedAttr("width", b.getI64IntegerAttr(width)),
      b.getNamedAttr("pair", b.getI64IntegerAttr(pair)),
      b.getNamedAttr("pageK", b.getI64IntegerAttr(pageK)),
      b.getNamedAttr("depth", b.getI64IntegerAttr(depth)),
      b.getNamedAttr("actDepth", b.getI64IntegerAttr(actDepth)),
      b.getNamedAttr("inflight", b.getI64IntegerAttr(inflight)),
      b.getNamedAttr("capacity", b.getI64IntegerAttr(capacity)),
      b.getNamedAttr("splits", b.getI64IntegerAttr(splits)),
      b.getNamedAttr("selectTokens", b.getI64IntegerAttr(selectTokens)),
      b.getNamedAttr("combineTokens", b.getI64IntegerAttr(combineTokens)),
      b.getNamedAttr("panel", b.getI64IntegerAttr(panel)),
      b.getNamedAttr("elementBytes", b.getI64IntegerAttr(elementBytes)),
      b.getNamedAttr("gemv", b.getBoolAttr(gemv)),
      b.getNamedAttr("replica", b.getBoolAttr(replica)),
      b.getNamedAttr("temporal", b.getBoolAttr(temporal)),
      b.getNamedAttr("seed", b.getBoolAttr(seed)),
      b.getNamedAttr("residentUp", b.getBoolAttr(residentUp)),
      b.getNamedAttr("residentDown", b.getBoolAttr(residentDown)),
      b.getNamedAttr("actWarps", b.getI64IntegerAttr(actWarps)),
      b.getNamedAttr("prefix", b.getI64IntegerAttr(prefix)),
      b.getNamedAttr("cuts", b.getBoolAttr(cuts)),
      b.getNamedAttr("sigma_cta", b.getI64IntegerAttr(snapCta)),
      b.getNamedAttr("sigma_cluster", b.getI64IntegerAttr(snapCluster)),
      b.getNamedAttr("sigma_global", b.getI64IntegerAttr(snapGlobal)),
      b.getNamedAttr("push_max", b.getI64IntegerAttr(pushMax)),
      b.getNamedAttr("pdl", b.getBoolAttr(pdl)),
      b.getNamedAttr("producerRegs", b.getI64IntegerAttr(producerRegs)),
      b.getNamedAttr("computeRegs", b.getI64IntegerAttr(computeRegs)),
      b.getNamedAttr("threads", b.getI64IntegerAttr(threads)),
      b.getNamedAttr("realloc", b.getBoolAttr(realloc)),
      b.getNamedAttr("smemAlign", b.getI64IntegerAttr(smemAlign)),
      b.getNamedAttr("workspaceAlign", b.getI64IntegerAttr(workspaceAlign)),
      b.getNamedAttr("recordsPerWarp", b.getI64IntegerAttr(recordsPerWarp)),
      b.getNamedAttr("timeoutMs", b.getI64IntegerAttr(timeoutMs)),
  });
}
Schedule Schedule::read(DictionaryAttr d) {
  return {
      integer(d, "batch"),
      integer(d, "groups"),
      integer(d, "grid"),
      integer(d, "cluster"),
      integer(d, "m"),
      integer(d, "states"),
      integer(d, "width"),
      integer(d, "pair"),
      integer(d, "pageK"),
      integer(d, "depth"),
      integer(d, "actDepth"),
      integer(d, "inflight"),
      integer(d, "capacity"),
      integer(d, "splits"),
      integer(d, "selectTokens"),
      integer(d, "combineTokens"),
      integer(d, "panel"),
      integer(d, "elementBytes"),
      d.getAs<BoolAttr>("gemv").getValue(),
      d.getAs<BoolAttr>("replica").getValue(),
      d.getAs<BoolAttr>("pdl").getValue(),
      d.getAs<BoolAttr>("cuts").getValue(),
      d.getAs<BoolAttr>("temporal").getValue(),
      d.getAs<BoolAttr>("seed").getValue(),
      d.getAs<BoolAttr>("residentUp").getValue(),
      d.getAs<BoolAttr>("residentDown").getValue(),
      integer(d, "actWarps"),
      integer(d, "prefix"),
      integer(d, "sigma_cta"),
      integer(d, "sigma_cluster"),
      integer(d, "sigma_global"),
      integer(d, "push_max"),
      d.getAs<BoolAttr>("fit").getValue(),
      d.getAs<BoolAttr>("receive").getValue(),
      d.getAs<BoolAttr>("countDesc").getValue(),
      d.getAs<DenseI64ArrayAttr>("widths").asArrayRef().vec(),
      integer(d, "producerRegs"),
      integer(d, "computeRegs"),
      integer(d, "threads"),
      d.getAs<BoolAttr>("realloc").getValue(),
      integer(d, "smemAlign"),
      integer(d, "workspaceAlign"),
      integer(d, "recordsPerWarp"),
      integer(d, "timeoutMs"),
      d.getAs<BoolAttr>("costRule").getValue(),
      d.getAs<BoolAttr>("merged").getValue(),
      d.getAs<BoolAttr>("claims").getValue(),
      integer(d, "phiUp"),
      integer(d, "phiDown"),
      integer(d, "lookahead"),
      d.getAs<DenseI64ArrayAttr>("cache").asArrayRef().vec(),
      integer(d, "channels"),
      d.getAs<DenseI64ArrayAttr>("prices").asArrayRef().vec(),
      d.getAs<DenseI64ArrayAttr>("loads").asArrayRef().vec(),
      d.getAs<StringAttr>("placement").getValue().str(),
      integer(d, "workers"),
      d.getAs<DenseI64ArrayAttr>("owners").asArrayRef().vec(),
      d.getAs<DenseI64ArrayAttr>("prefixOwners").asArrayRef().vec(),
      d.getAs<DenseI64ArrayAttr>("chargesNs").asArrayRef().vec(),
      d.getAs<DenseI64ArrayAttr>("readyNs").asArrayRef().vec(),
  };
}

tile::OptionAttr Schedule::option(tile::Contract c) const {
  const auto &g = *this;
  auto form = c.getEpilogue() == tile::Finish::logits
                  ? (g.gemv ? tile::Form::rows_gemv : tile::Form::mma_splitk)
              : c.getExperts() == tile::Experts::routed ? tile::Form::line
                                                        : tile::Form::static_;
  if (auto menu = c.getMenuAttr())
    for (auto attr : menu) {
      auto item = cast<tile::OptionAttr>(attr);
      if (item.getForm() == form &&
          (item.getCut() == tile::Cut::page) == (form == tile::Form::line && g.cuts) &&
          (form == tile::Form::rows_gemv ||
           (item.getStates() == g.states && item.getActGroup() == g.pair)))
        return item;
    }
  return {};
}

namespace {
llvm::Error derive(tile::Layer layer, Schedule &g) {
  auto *ctx = layer.getContext();
  auto dim = [&](StringRef name) { return integer(layer.getDims(), name); };
  bool internal = layer.getMode() == graph::Mode::internal;
  if (g.batch > UINT16_MAX || dim(schema::E) > UINT16_MAX || g.splits > UINT16_MAX)
    return llvm::createStringError(
        "bucket, experts or split index exceeds 16-bit command coordinates");
  int64_t pairs = g.batch * dim(schema::K);
  int64_t blocks = std::min(pairs, dim(schema::E) + pairs / g.width);
  // A worker may own the entire domain under an arbitrary static load.
  g.capacity = 1 + g.claims + (g.seed ? g.seedCount(dim(schema::E)) : 0);
  for (auto c : layer.getOps<tile::Contract>()) {
    if (c.getExperts() == tile::Experts::routed) {
      auto order =
          tile::OrderAttr::get(ctx, g.temporal ? tile::Order::temporal : tile::Order::spatial);
      auto prefix = tile::PrefixAttr::get(ctx, g.seed     ? tile::Prefix::ring
                                               : g.prefix ? tile::Prefix::l2
                                                          : tile::Prefix::none);
      if (!c.getOrdersAttr() || !llvm::is_contained(c.getOrdersAttr(), order) ||
          (c.getEpilogue() == tile::Finish::swiglu &&
           (!c.getPrefixesAttr() || !llvm::is_contained(c.getPrefixesAttr(), prefix))))
        return llvm::createStringError("requested order or prefix unavailable for @%s",
                                       c.getSymName().str().c_str());
    }
    if (!g.option(c))
      return llvm::createStringError("no legal menu item for @%s (S=%lld, act_group=%lld)",
                                     c.getSymName().str().c_str(), (long long)g.states,
                                     (long long)g.pair);
    auto rows = llvm::divideCeil(c.getRows(), g.rows());
    if (rows > UINT16_MAX || c.getDepth() / g.panel > UINT16_MAX)
      return llvm::createStringError("row or page coordinate exceeds 16-bit command for @%s",
                                     c.getSymName().str().c_str());
    if (c.getExperts() == tile::Experts::routed) {
      auto perGroup = llvm::divideCeil(rows, g.pair) * blocks;
      g.capacity += perGroup * (c.getEpilogue() == tile::Finish::weighted_slot ? 2 : 1);
    } else {
      bool router = c.getEpilogue() == tile::Finish::logits;
      auto units = router && g.gemv
                       ? 1
                       : llvm::divideCeil(rows, g.pair) * llvm::divideCeil(g.batch, g.width) *
                             (router ? g.splits : 1);
      g.capacity += router && g.gemv ? std::min<int64_t>(c.getRows(), g.grid) : units;
    }
  }
  if (internal) {
    auto units = llvm::divideCeil(g.batch, g.selectTokens);
    g.capacity += units;
  }
  if (dim(schema::E) > UINT16_MAX || g.batch * dim(schema::K) > UINT16_MAX + 1)
    return llvm::createStringError("planner requires 16-bit expert and pair indices");
  if (g.capacity > INT32_MAX)
    return llvm::createStringError("command count exceeds signed fill cursor");

  return llvm::Error::success();
}
llvm::Error validate(tile::Layer layer, Schedule &g, const TargetSpec &t, const DeviceInfo &d) {
  auto bad = [](StringRef path, StringRef msg) {
    return llvm::createStringError("compile.%s: %s", path.str().c_str(), msg.str().c_str());
  };
  if (g.groups != 2 && g.groups != 3)
    return bad("kernel.groups", "expected 2 or 3");
  if (g.states != 1 && g.states != 2)
    return bad("kernel.states", "expected 1 or 2");
  if ((g.pair != 1 && g.pair != 2) || g.groups % g.pair)
    return bad("kernel.pair", "must divide groups and be 1 or 2");
  if (g.claims && (g.pair != 1 || g.seed || g.residentUp || g.residentDown))
    return bad("claims.enabled", "requires independent streaming rings without ring prefixes");
  if (g.inflight < 1 || g.inflight > 2)
    return bad("kernel.mma_inflight", "expected 1 or 2");
  if (g.depth <= g.inflight)
    return bad("kernel.depth", "must exceed kernel.mma_inflight");
  if (g.actDepth <= g.inflight)
    return bad("kernel.act.depth", "must exceed kernel.mma_inflight");
  if (g.actWarps < 1 || g.actWarps > 2)
    return bad("kernel.act.warps", "expected 1 or 2");
  if (g.pdl && !t.has({"launch.pdl"}))
    return bad("kernel.pdl", "unsupported by target");
  if (!g.pageK || g.pageK % g.panel ||
      llvm::any_of(layer.getOps<tile::Contract>(), [&](auto c) { return c.getDepth() % g.pageK; }))
    return bad("kernel.page_k", "must be a panel multiple dividing all contracts");
  if (!g.combineTokens || g.combineTokens > UINT16_MAX)
    return bad("combine.tokens", "outside command range");
  if (!g.selectTokens || g.selectTokens > UINT16_MAX)
    return bad("prologue.select.tokens_per_unit", "outside command range");
  auto pages = integer(layer.getDims(), schema::H) / g.pageK;
  if (!g.splits || pages % g.splits ||
      ((g.gemv || layer.getMode() == graph::Mode::external) && g.splits != 1))
    return bad("prologue.router.splits", "must divide H/page_k and equal one for gemv or external");
  if (layer.getMode() == graph::Mode::external && (g.gemv || g.replica))
    return bad(g.gemv ? "prologue.router.form" : "prologue.select.placement",
               "external routing has no prologue");
  if (g.prefix + g.seed > pages)
    return bad("prefix.pages", "exceeds available pages");
  if (!g.receive && ((g.channels & 1 && g.snapCta < 32768) ||
                     (g.channels & 2 && g.cluster > 1 && g.snapCluster < 32768 && g.pushMax)))
    return bad("cuts.receive_slots", "local transfers require one slot");
  g.cuts = true;
  auto active = d.maxActiveClusters.find(g.cluster);
  if (!t.has({"cluster.max_portable"}) ||
      (g.cluster > t.clusterPortable && !t.has({"cluster.max_nonportable"})) ||
      active == d.maxActiveClusters.end() || !active->second)
    return bad("kernel.cluster", "unsupported or nonresident");
  g.grid = g.cluster * active->second;
  auto count = g.grid * g.actRings();
  if (g.workers < 0)
    g.workers = count;
  if (!g.workers || g.workers > count)
    return bad("static.workers", "expected 1..worker count");
  if (g.placement != "explicit" && !g.owners.empty())
    return bad("static.explicit", "requires explicit placement");
  auto invalidWorker = [&](auto w) { return w < 0 || w >= count; };
  if (llvm::any_of(g.owners, invalidWorker))
    return bad("static.explicit", "invalid worker");
  if (!g.prefixOwners.empty() && (g.prefixOwners.size() != integer(layer.getDims(), schema::E) ||
                                  llvm::any_of(g.prefixOwners, invalidWorker)))
    return bad("prefix.assignment", "expected one valid worker per expert");
  g.threads = threadsPerGroup * (1 + g.groups);
  if (g.threads > t.threadsPerCtaMax)
    return bad("kernel.groups", "thread budget exceeded");
  int64_t step = t.regs.realloc ? t.regs.realloc->step : t.regs.allocStep;
  auto initial = std::min(t.regs.filePerSm, d.regsPerSm) / g.threads / step * step;
  if (!g.computeRegs || !g.producerRegs || g.computeRegs % step || g.producerRegs % step ||
      (t.regs.realloc &&
       (!t.regs.realloc->contains(g.computeRegs) || !t.regs.realloc->contains(g.producerRegs))) ||
      g.computeRegs * g.groups + g.producerRegs > initial * (1 + g.groups))
    return bad("kernel.registers", "invalid register allocation");
  int64_t prev = 0;
  for (auto n : g.widths) {
    if (n <= prev || n > 256 || n % 8 || !t.mma.n.contains(n))
      return bad("kernel.widths", "expected increasing legal multiples of 8 through 256");
    prev = n;
  }
  if (g.width * g.rows() >= g.computeRegs * threadsPerGroup)
    return bad("kernel.registers.compute", "insufficient accumulator registers");
  if (auto error = derive(layer, g))
    return error;
  auto bytes = g.shared(layer.getDims(), g.smemAlign, [](auto...) {});
  if (bytes > std::min(t.smemPerCtaMax, d.smemPerBlockOptin))
    return bad("kernel.depth", "aligned shared memory exceeds device or target limit");
  return llvm::Error::success();
}
struct RuleChooser {
  const ScheduleFile &file;
  tile::Layer layer;
  const TargetSpec &target;
  const DeviceInfo &device;
  const Policy &p;
  const CostModel &cost;
  MLIRContext *ctx;
  int64_t dim(StringRef key) { return integer(layer.getDims(), key); }
  // M5 replaces the equal frequency prior over power-of-two token lengths.
  // Keep the extremes for decode and for full tiles. Compare each inner
  // specialization with padding that length to the next retained width.
  llvm::Error selectWidths(Schedule &g) {
    if (!p.widths.empty() || g.widths.size() <= 2)
      return llvm::Error::success();
    if (device.smClockKHz <= 0)
      return llvm::createStringError("device.sm_clock_khz must be positive for dispatch pricing");
    auto dispatch = [&](size_t count) -> llvm::Expected<double> {
      auto bytes = cost.dispatchBytes(count);
      if (!bytes)
        return bytes.takeError();
      auto cycles = cost.dispatchPenalty(count, *bytes);
      if (!cycles)
        return cycles.takeError();
      return *cycles * 1e6 / device.smClockKHz;
    };
    auto count = g.widths.size();
    for (size_t i = count - 2; i > 0; --i) {
      auto full = dispatch(g.widths.size());
      if (!full)
        return full.takeError();
      auto reduced = dispatch(g.widths.size() - 1);
      if (!reduced)
        return reduced.takeError();
      double saved = 0;
      for (bool down : {false, true}) {
        auto sample = cost.sample({down ? "w2" : "w13", g.widths[i + 1], g.states, g.pageK,
                                   (down ? g.residentDown : g.residentUp) ? "resident" : "stream",
                                   g.pair, true});
        if (!sample)
          return sample.takeError();
        auto page = cost.unitCost(*sample);
        if (!page)
          return page.takeError();
        // Optimistic estimate of avoidable work for the padded columns.
        saved += *page * dim(down ? schema::I : schema::H) / sample->pageK *
                 (g.widths[i + 1] - g.widths[i]) / g.widths[i + 1];
      }
      if (saved < 2 * count * (*full - *reduced))
        g.widths.erase(g.widths.begin() + i);
    }
    return llvm::Error::success();
  }
  llvm::Expected<Schedule> choose(int64_t index, RegisterBudget budget) {
    Schedule g{};
    g.batch = layer.getBuckets()[index];
    g.groups = p.warps.computeWgs;
    if (g.groups != 2 && g.groups != 3)
      return llvm::createStringError("warps.compute_wgs must be 2 or 3");
    g.cluster = p.clusterSize;
    auto capacity = device.maxActiveClusters.find(g.cluster);
    if (!target.has({"cluster.max_portable"}) ||
        (g.cluster > target.clusterPortable && !target.has({"cluster.max_nonportable"})) ||
        capacity == device.maxActiveClusters.end() || !capacity->second)
      return llvm::createStringError("cluster.size=%lld unavailable, unverified or nonresident",
                                     (long long)g.cluster);
    g.grid = g.cluster * capacity->second;
    g.m = target.mma.m;
    // M5 replaces these policy thresholds with costed synthesis.
    g.states = p.states.size() == 1 ? p.states.front() : p.states[index];
    g.width = std::min<int64_t>(budget.width(target, p, g.states),
                                std::max<uint64_t>(8, llvm::PowerOf2Ceil(g.batch)));
    if (g.width < 8)
      return llvm::createStringError("insufficient accumulator registers");
    g.fit = p.fit;
    g.countDesc = false; // M5 replaces the rule default.
    g.placement = "round_robin";
    g.workers = -1;
    g.channels = 7;
    g.costRule = false;
    g.merged = false;
    g.cache = {1, 0, 1, 0, 1, 0, 3, 0, 3, 0}; // M5 replaces the eviction hints.
    g.claims = false;                         // M5 replaces the disabled pool default.
    if (!p.widths.empty()) {
      int64_t prev = 0;
      for (auto n : p.widths) {
        if (n <= prev || n % 8 || n > 256 || n > budget.width(target, p, g.states))
          return llvm::createStringError("kernel.widths must be strictly increasing register-safe "
                                         "multiples of 8 up to 256, got %lld",
                                         (long long)n);
        prev = n;
      }
      g.width = prev;
    }
    g.snapCta = p.snapCta;
    g.snapCluster = p.snapCluster;
    g.snapGlobal = p.snapGlobal;
    g.pushMax = p.pushMax;
    g.temporal = p.temporal[p.temporal.size() == 1 ? 0 : index];
    g.seed = p.prefixRing[p.prefixRing.size() == 1 ? 0 : index];
    g.prefix = p.prefixPages;
    if (g.seed && !g.prefix)
      return llvm::createStringError("prefix.ring needs positive prefix.pages");
    if (!target.has({"copy.cache_hint"}))
      return llvm::createStringError("copy.cache_hint unavailable or unverified");
    g.receive = p.receiveSlots;
    bool local = g.snapCta < 32768 || (g.cluster > 1 && g.snapCluster < 32768 && g.pushMax);
    if (local && !g.receive)
      return llvm::createStringError(
          "cuts.receive_slots: local or cluster transfers require one receive slot per group");
    // Global cuts can be enabled by a runtime update on any bucket.
    g.cuts = true;
    g.widths = p.widths;
    if (g.widths.empty())
      for (int64_t n = 8; n <= g.width; n *= 2)
        g.widths.push_back(n);
    g.pair = p.pair ? p.pair : (g.width >= p.pairMin ? 2 : 1);
    g.elementBytes = layer.getDtype().getIntOrFloatBitWidth() / 8;
    g.panel = panelBytes / g.elementBytes;
    if ((dim(schema::I) * g.elementBytes) % 16)
      return llvm::createStringError(
          "jq-tile-to-warp: I times element size must be a multiple of 16 bytes");
    g.gemv = layer.getMode() == graph::Mode::internal &&
             (p.router.form == "gemv" || (p.router.form == "auto" && g.batch <= p.router.gemvMax));
    g.replica = layer.getMode() == graph::Mode::internal && g.batch <= p.select.replicateMax;
    g.pdl = target.has({"launch.pdl"});
    g.inflight = p.mmaInflight;
    g.selectTokens = p.select.taskTokens;
    g.combineTokens = p.combineBlock;
    // Bound static command storage before picking a page width.
    bool internal = layer.getMode() == graph::Mode::internal;
    if (g.gemv && p.router.splits > 1)
      return llvm::createStringError("prologue.router.splits must equal one for gemv");
    g.splits = !internal || g.gemv
                   ? 1
                   : (p.router.splits ? p.router.splits
                                      : std::min(p.router.maxSplits, dim(schema::H) / g.panel));
    if (auto error = derive(layer, g))
      return error;
    auto limit = std::min(target.smemPerCtaMax, device.smemPerBlockOptin);
    auto minDepth = std::max(p.ring.minDepth, g.inflight + 1);
    if (p.depth) {
      if (p.depth < minDepth)
        return llvm::createStringError(
            "kernel.depth must exceed kernel.mma_inflight and meet ring.min_depth");
      minDepth = p.depth;
    }
    SmallVector<RingCandidate> candidates;
    for (int64_t k : p.ring.pageK) {
      if (k % g.panel || !llvm::all_of(layer.getOps<tile::Contract>(),
                                       [&](auto c) { return c.getDepth() % k == 0; }))
        continue;

      g.pageK = k;
      g.depth = 0;
      for (auto act : p.ring.actDepth) {
        if (act <= g.inflight)
          continue;
        g.actDepth = act;
        // Choose the base rings without reserving optional mechanisms.
        auto base = g;
        base.seed = base.receive = false;
        auto left = limit - base.shared(layer.getDims(), p.align.smem, [](auto...) {});
        int64_t depth = left / (g.groups * (g.weightBytes() + 16));
        if (p.depth)
          depth = std::min(depth, p.depth);
        if (depth >= minDepth)
          candidates.push_back({k, g.weightBytes(), depth, act, limit - left});
      }
    }
    auto ring = cost.selectRing(candidates, g.groups, minDepth);
    if (!ring)
      return ring.takeError();
    g.pageK = ring->pageK;
    g.depth = ring->depth;
    if (g.prefix && g.prefix + g.seed > dim(schema::H) / g.pageK)
      return llvm::createStringError("prefix.pages exceeds the selected page range");
    if (internal && !g.gemv) {
      int64_t pages = dim(schema::H) / g.pageK;
      if (p.router.splits && pages % g.splits)
        return llvm::createStringError(
            "prologue.router.splits=%lld must divide H / kernel.page_k=%lld", (long long)g.splits,
            (long long)pages);
      // M5 replaces the largest legal factor under the policy ceiling.
      while (pages % g.splits)
        --g.splits;
    }
    g.actDepth = ring->actDepth;
    g.actWarps = p.actWarps;
    g.residentUp = p.residentUp;
    g.residentDown = p.residentDown;
    if (auto error = selectWidths(g))
      return error;
    auto total = g.shared(layer.getDims(), p.align.smem, [](auto...) {});
    if (total > limit)
      return llvm::createStringError(
          "%s: combined optional storage requires %lld bytes, budget %lld",
          g.seed      ? "prefix.form"
          : g.receive ? "cuts.receive_slots"
                      : "kernel.act.mode",
          (long long)total, (long long)limit);
    g.producerRegs = budget.producerRegs;
    g.computeRegs = budget.computeRegs;
    g.threads = budget.threads;
    g.realloc = budget.realloc;
    g.smemAlign = p.align.smem;
    g.workspaceAlign = p.align.workspace;
    g.recordsPerWarp = p.recordsPerWarp;
    g.timeoutMs = p.timeoutMs;
    return g;
  }

  llvm::Expected<DictionaryAttr> run() {
    auto valid = [&](auto &v) { return v.size() == 1 || v.size() == layer.getBuckets().size(); };
    if (!valid(p.temporal) || !valid(p.prefixRing))
      return llvm::createStringError("sharing.order and prefix.ring must be scalar or per bucket");
    if (p.states.size() != 1 && p.states.size() != layer.getBuckets().size())
      return llvm::createStringError("states.per_wg must be scalar or per bucket");
    auto allocation = p;
    if (layer.getDims().get(schema::Is) && dim(schema::Is) &&
        layer.getMode() == graph::Mode::internal)
      allocation.warps.producerRegs = p.warps.sharedRouterProducerRegs;
    auto regs = RegisterBudget::get(target, allocation);
    if (!regs)
      return regs.takeError();

    Builder b(ctx);
    NamedAttrList buckets;
    for (auto [i, batch] : llvm::enumerate(layer.getBuckets())) {
      auto result = choose(i, *regs);
      if (!result)
        return llvm::createStringError("buckets.%lld.%s", (long long)batch,
                                       llvm::toString(result.takeError()).c_str());
      if (auto err = file.apply(*result))
        return err;
      if (auto err = validate(layer, *result, target, device))
        return llvm::createStringError("buckets.%lld.%s", (long long)batch,
                                       llvm::toString(std::move(err)).c_str());
      if (auto err = estimateCosts(*result, layer, cost))
        return llvm::createStringError("buckets.%lld.runtime.partition: %s", (long long)batch,
                                       llvm::toString(std::move(err)).c_str());
      buckets.append(std::to_string(batch), result->attr(b));
    }
    return b.getDictionaryAttr({b.getNamedAttr("schema", b.getI64IntegerAttr(1)),
                                b.getNamedAttr("buckets", buckets.getDictionary(ctx))});
  }
};

class ChooseSchedule : public impl::ChooseScheduleBase<ChooseSchedule> {
  void runOnOperation() override {
    if (auto error = run()) {
      getOperation().emitError("jq-choose-schedule: ") << llvm::toString(std::move(error));
      signalPassFailure();
    }
  }
  llvm::Error run() {
    auto module = getOperation();
    auto layers = module.getOps<tile::Layer>();
    if (!llvm::hasSingleElement(layers))
      return llvm::createStringError("expected one layer");
    auto target = TargetSpec::read(module->getAttrOfType<DictionaryAttr>("jq.target"), "jq.target");
    if (!target)
      return target.takeError();
    auto device = DeviceInfo::read(module->getAttrOfType<DictionaryAttr>("jq.device"), "jq.device");
    if (!device)
      return device.takeError();
    auto policy = Policy::read(module->getAttrOfType<DictionaryAttr>("jq.policy"), "jq.policy");
    if (!policy)
      return policy.takeError();
    auto profile = module->getAttrOfType<StringAttr>("jq.calibration");
    if (!profile)
      return llvm::createStringError("missing jq.calibration");
    auto cost = CostModel::parse(profile.getValue());
    if (!cost)
      return cost.takeError();
    auto layer = *layers.begin();
    auto targetAttr = module->getAttrOfType<DictionaryAttr>("jq.target");
    OpRegistry registry(module->getAttrOfType<ArrayAttr>("jq.ops"), targetAttr, *target);
    Builder b(&getContext());
    StringRef dtype = layer.getDtype().isBF16() ? "bf16" : "f16";
    auto detail =
        (" (mma.family=" + target->mma.family + ", a=" + dtype + ", b=" + dtype + ", acc=f32)")
            .str();
    auto step = registry.select("jq_warp.step",
                                {b.getNamedAttr("T", b.getStringAttr(dtype)),
                                 b.getNamedAttr("M", b.getI64IntegerAttr(target->mma.m))},
                                {}, 0, 0, detail);
    if (!step)
      return step.takeError();
    auto source = module->getAttrOfType<StringAttr>("jq.schedule_file");
    auto file = ScheduleFile::load(source ? source.getValue() : StringRef{}, layer, *device);
    if (!file)
      return file.takeError();
    auto result =
        RuleChooser{*file, *layers.begin(), *target, *device, *policy, *cost, &getContext()}.run();
    if (!result)
      return result.takeError();
    NamedAttrList selected(*result);
    selected.append("step", step->get("name"));
    module->setAttr("jq.schedule", selected.getDictionary(&getContext()));
    return llvm::Error::success();
  }
};
} // namespace
} // namespace jq
