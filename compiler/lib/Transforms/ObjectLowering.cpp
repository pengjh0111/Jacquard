#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/CostModel.h"
#include "jq/Support/Derived.h"
#include "jq/Support/Geometry.h"
#include "jq/Support/OpRegistry.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/FormatVariadic.h"

using namespace mlir;
namespace jq {
DictionaryAttr Geometry::attr(Builder &b) const {
  return b.getDictionaryAttr({
      b.getNamedAttr("receive", b.getBoolAttr(receive)),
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
  });
}
Geometry Geometry::read(DictionaryAttr d) {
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
      d.getAs<DenseI64ArrayAttr>("widths").asArrayRef().vec(),
  };
}

namespace {
using namespace warp;
struct Lowering {
  tile::Layer layer;
  const TargetSpec &target;
  const DeviceInfo &device;
  const Policy &p;
  OpRegistry &registry;
  const CostModel &cost;
  OpBuilder b;
  Location loc;
  MLIRContext *ctx;
  StringRef dtype;
  int64_t code = 0;
  llvm::SmallDenseMap<RoleKind, FlatSymbolRefAttr> roles{};
  llvm::SmallDenseMap<tile::Finish, FlatSymbolRefAttr> finishes{};
  std::string diagnostic;

  NamedAttribute named(StringRef k, Attribute value) { return b.getNamedAttr(k, value); }
  NamedAttribute number(StringRef k, int64_t v) { return named(k, b.getI64IntegerAttr(v)); }
  NamedAttribute text(StringRef k, StringRef v) { return named(k, b.getStringAttr(v)); }
  FlatSymbolRefAttr ref(StringRef v) { return FlatSymbolRefAttr::get(ctx, v); }
  NamedAttribute name(StringRef v) { return text("sym_name", v); }
  int64_t dim(StringRef key) { return integer(layer.getDims(), key); }
  FlatSymbolRefAttr select(StringRef key, ArrayRef<NamedAttribute> params = {}, int64_t k = 0,
                           int64_t e = 0, StringRef detail = {}) {
    auto op = registry.select(key, params, {}, k, e, detail);
    if (!op) {
      auto error = llvm::toString(op.takeError());
      if (diagnostic.empty())
        diagnostic = error;
      return ref("unresolved");
    }
    return ref(string(*op, "name"));
  }
  tile::OptionAttr option(tile::Contract c, Geometry g) {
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

  llvm::Expected<Geometry> geometry(int64_t index, RegisterBudget budget) {
    Geometry g{};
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
    g.cuts =
        g.seed || g.receive || g.snapGlobal < 32768 || (g.cluster > 1 && g.snapCluster < 32768);
    g.widths = p.widths;
    if (g.widths.empty())
      for (int64_t n = 8; n <= g.width; n *= 2)
        g.widths.push_back(n);
    g.pair = p.pair ? p.pair : (g.width >= p.pairMin ? 2 : 1);
    g.elementBytes = layer.getDtype().getIntOrFloatBitWidth() / 8;
    g.panel = p.tile.bkBytes / g.elementBytes;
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
    if (g.batch > UINT16_MAX || dim(schema::E) > UINT16_MAX || g.splits > UINT16_MAX)
      return llvm::createStringError(
          "bucket, experts or split index exceeds 16-bit command coordinates");
    int64_t pairs = g.batch * dim(schema::K);
    int64_t blocks = std::min(pairs, dim(schema::E) + pairs / g.width);
    // An interval rounds twice, first at CTA and then WG boundaries.
    g.capacity = 1 + (g.seed ? llvm::divideCeil(dim(schema::E), g.grid) : 0);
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
      if (!option(c, g))
        return llvm::createStringError("no legal menu item for @%s (S=%lld, act_group=%lld)",
                                       c.getSymName().str().c_str(), (long long)g.states,
                                       (long long)g.pair);
      auto rows = llvm::divideCeil(c.getRows(), g.rows());
      if (rows > UINT16_MAX || c.getDepth() / g.panel > UINT16_MAX)
        return llvm::createStringError("row or page coordinate exceeds 16-bit command for @%s",
                                       c.getSymName().str().c_str());
      if (c.getExperts() == tile::Experts::routed) {
        auto perGroup = llvm::divideCeil(rows * blocks, g.grid * g.groups) + 2;
        g.capacity += perGroup * (c.getEpilogue() == tile::Finish::weighted_slot ? 2 : 1);
      } else {
        bool router = c.getEpilogue() == tile::Finish::logits;
        auto units = router && g.gemv
                         ? 1
                         : llvm::divideCeil(rows, g.pair) * llvm::divideCeil(g.batch, g.width) *
                               (router ? g.splits : 1);
        g.capacity += llvm::divideCeil(units, g.grid) + 1;
      }
    }
    if (internal) {
      auto units = llvm::divideCeil(g.batch, g.selectTokens);
      g.capacity += g.replica ? units : llvm::divideCeil(units, g.grid);
    }
    if (dim(schema::E) > UINT16_MAX || g.batch * dim(schema::K) > UINT16_MAX + 1)
      return llvm::createStringError("planner requires 16-bit expert and pair indices");
    if (g.capacity > UINT16_MAX)
      return llvm::createStringError("command count exceeds 16-bit fill index");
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
        base.seed = base.cuts = false;
        if (g.seed)
          base.capacity -= llvm::divideCeil(dim(schema::E), g.grid);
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
    auto total = g.shared(layer.getDims(), p.align.smem, [](auto...) {});
    if (total > limit)
      return llvm::createStringError(
          "%s: combined optional storage requires %lld bytes, budget %lld",
          g.seed      ? "prefix.form"
          : g.receive ? "cuts.receive_slots"
                      : "kernel.act.mode",
          (long long)total, (long long)limit);
    return g;
  }

  void role(StringRef symbol, RoleKind kind, int64_t start, int64_t end, int64_t regs) {
    createOp<Role>(b, loc,
                   {name(symbol), named("kind", RoleKindAttr::get(ctx, kind)),
                    number("begin", start), number("end", end), number("regs", regs)});
    roles[kind] = ref(symbol);
  }
  FlatSymbolRefAttr opcode(StringRef symbol, RoleKind kind, Action action, Scope scope,
                           FlatSymbolRefAttr implementation, ArrayRef<NamedAttribute> params = {}) {
    createOp<Opcode>(b, loc,
                     {name(symbol), number("code", code++), named("role", roles.lookup(kind)),
                      named("action", ActionAttr::get(ctx, action)),
                      named("scope", ScopeAttr::get(ctx, scope)), named("impl", implementation),
                      named("params", b.getDictionaryAttr(params))});
    return ref(symbol);
  }
  void resources(Geometry g) {
    auto queue = [&](StringRef symbol, QueueKind kind, int group, FlatSymbolRefAttr ring = {}) {
      auto impl = select(ring ? "jq_warp.queue.fill" : "jq_warp.queue.command");
      NamedAttrList attrs({name(symbol), named("kind", QueueKindAttr::get(ctx, kind)),
                           number("group", group), number("capacity", g.capacity),
                           named("impl", impl), named("scope", ScopeAttr::get(ctx, Scope::cta))});
      if (ring)
        attrs.append("ring", ring);
      createOp<Queue>(b, loc, attrs.getAttrs());
    };
    for (int i = 0; i < g.groups; ++i) {
      queue("commands" + std::to_string(i), QueueKind::command, i);
      for (auto operand : {Operand::weight, Operand::act}) {
        bool act = operand == Operand::act;
        if (act && i % g.pair)
          continue;
        auto n = stringifyOperand(operand).str() + std::to_string(i);
        int slots = act ? g.actDepth : g.depth;
        createOp<Ring>(
            b, loc,
            {name(n), number("group", i), named("operand", OperandAttr::get(ctx, operand)),
             number("slots", slots), number("slot_bytes", act ? g.actBytes() : g.weightBytes()),
             number("consumers", act ? g.pair : 1), named("scope", ScopeAttr::get(ctx, Scope::cta)),
             named("impl", select("jq_warp.ring", {number("Stages", slots)}))});
        queue("fill_" + n, QueueKind::fill, i, ref(n));
      }
    }
  }
  FlatSymbolRefAttr finish(tile::Finish kind) {
    if (auto found = finishes.lookup(kind))
      return found;
    FlatSymbolRefAttr impl;
    switch (kind) {
    case tile::Finish::swiglu:
      impl = select(schema::swiglu, {text("T", dtype)});
      break;
    case tile::Finish::logits:
    case tile::Finish::store_f32:
      impl = select(schema::identity);
      break;
    case tile::Finish::weighted_slot:
      impl = select("jq_warp.finish.weighted_slot");
      break;
    }
    return finishes[kind] = opcode(tile::stringifyFinish(kind), RoleKind::compute, Action::finish,
                                   Scope::wg, impl);
  }
  llvm::Error lower() {
    auto valid = [&](auto &v) { return v.size() == 1 || v.size() == layer.getBuckets().size(); };
    if (!valid(p.temporal) || !valid(p.prefixRing))
      return llvm::createStringError("sharing.order and prefix.ring must be scalar or per bucket");
    if (p.states.size() != 1 && p.states.size() != layer.getBuckets().size())
      return llvm::createStringError("states.per_wg must be scalar or per bucket");
    auto regs = RegisterBudget::get(target, p);
    if (!regs)
      return regs.takeError();
    auto detail =
        (" (mma.family=" + target.mma.family + ", a=" + dtype + ", b=" + dtype + ", acc=f32)")
            .str();
    auto stepImpl =
        select("jq_warp.step", {text("T", dtype), number("M", target.mma.m)}, 0, 0, detail);
    if (!diagnostic.empty())
      return llvm::createStringError("%s", diagnostic.c_str());
    int64_t maxPartial = 0;
    SmallVector<Attribute> placements;
    for (auto [i, batch] : llvm::enumerate(layer.getBuckets())) {
      auto geo = geometry(i, *regs);
      if (!geo)
        return geo.takeError();
      auto g = *geo;
      code = 0;
      roles.clear();
      finishes.clear();
      b.setInsertionPointToEnd(&layer.getBody().front());
      NamedAttrList attrs({name("cfg" + std::to_string(batch)),
                           number("warps", regs->threads / warpSize), named("choices", g.attr(b))});
      if (regs->realloc)
        attrs.append("realloc", b.getUnitAttr());
      auto config = createOp<Config>(b, loc, attrs.getAttrs(), {}, {}, true);
      b.setInsertionPointToEnd(&config.getBody().front());
      int index = 0;
      for (auto kind : {RoleKind::control, RoleKind::weight, RoleKind::act, RoleKind::aux}) {
        if (kind == RoleKind::aux && g.actWarps == 2)
          continue;
        int count = kind == RoleKind::act ? g.actWarps : 1;
        role(stringifyRoleKind(kind), kind, index, index + count, regs->producerRegs);
        index += count;
      }
      role("compute", RoleKind::compute, index, regs->threads / warpSize, regs->computeRegs);
      resources(g);
      auto weight =
          opcode("load", RoleKind::weight, Action::fill, Scope::cta,
                 select("jq_warp.fill.weight",
                        {text("T", dtype), number("Rows", g.rows()), number("PageK", g.pageK)}));
      auto activation = [&](tile::ActsIndex index) {
        auto key = tile::stringifyActsIndex(index);
        auto impl =
            select("jq_warp.fill.act",
                   {text("T", dtype), number("BK_bytes", p.tile.bkBytes), text("index", key)});
        auto attr = tile::ActsIndexAttr::get(ctx, index);
        return opcode(index == tile::ActsIndex::pair ? "rows" : "gather", RoleKind::act,
                      Action::fill, Scope::cta, impl, {named("index", attr)});
      };
      auto act = activation(tile::ActsIndex::token);
      auto contiguous = activation(tile::ActsIndex::pair);
      auto step = opcode("step", RoleKind::compute, Action::step, Scope::wg, stepImpl,
                         {number("M", g.m), number("S", g.states)});
      opcode("wait", RoleKind::compute, Action::wait, Scope::gpu, select("jq_warp.counter"));
      opcode("end", RoleKind::compute, Action::end, Scope::wg, select("jq_warp.queue.command"));
      opcode("plan", RoleKind::control, Action::plan, Scope::cta, select("jq_warp.plan"));
      opcode("reduce", RoleKind::compute, Action::reduce, Scope::gpu,
             select("jq_warp.reduce.combine", {text("T", dtype)}));
      if (g.cuts) {
        maxPartial =
            std::max(maxPartial, (2 * g.groups * g.grid + (g.seed ? g.pair * dim(schema::E) : 0)) *
                                     g.width * g.rows());
        if (g.seed)
          opcode("drop", RoleKind::compute, Action::drop, Scope::wg,
                 select("jq_warp.ring",
                        {number("Stages",
                                g.pair * g.prefix * llvm::divideCeil(dim(schema::E), g.grid))}));
        opcode("merge", RoleKind::compute, Action::reduce, Scope::gpu,
               select("jq_warp.reduce.partial"), {named("partial", b.getUnitAttr())});
        if (g.receive)
          opcode("local", RoleKind::compute, Action::move, Scope::cta, select("jq_warp.move.cta"));
        if (g.receive && g.cluster > 1 && g.pushMax) {
          for (auto c : layer.getOps<tile::Contract>())
            if (c.getExperts() == tile::Experts::routed &&
                (!c.getChannelsAttr() ||
                 !llvm::is_contained(c.getChannelsAttr(),
                                     tile::TransferAttr::get(ctx, tile::Transfer::cluster))))
              return llvm::createStringError("cluster page transfer unavailable or unverified");
          opcode("remote", RoleKind::compute, Action::move, Scope::cluster,
                 select("jq_warp.move.cluster"));
        }
        opcode("global", RoleKind::compute, Action::move, Scope::gpu,
               select("jq_warp.move.global"));
      }
      auto program = [&](StringRef source, ArrayRef<Attribute> ops) {
        createOp<StaticProgram>(
            b, loc, {named("source", ref(source)), named("opcodes", b.getArrayAttr(ops))});
      };
      for (auto c : layer.getOps<tile::Contract>()) {
        auto choice = option(c, g);
        if (choice.getForm() == tile::Form::rows_gemv) {
          auto rows = opcode("dot", RoleKind::compute, Action::router, Scope::wg,
                             select("jq_warp.router.rows", {text("T", dtype)}));
          program(c.getSymName(), {rows});
          continue;
        }
        bool continuous =
            c.getActsIndex() == tile::ActsIndex::pair ||
            layer.lookupSymbol<tile::Buffer>(c.getActs()).getKind() == tile::BufferKind::h;
        if (continuous && (c.getDepth() * g.elementBytes) % 16)
          return llvm::createStringError(
              "jq-tile-to-warp: @%s activation stride must be a multiple of 16 bytes",
              c.getSymName().str().c_str());
        auto end = finish(c.getEpilogue());
        createOp<Line>(b, loc,
                       {name((c.getSymName() + "_line").str()),
                        named("contract", ref(c.getSymName())), number("rows", g.rows()),
                        number("pages", c.getDepth() / g.pageK), number("page_k", g.pageK),
                        named("cut", tile::CutAttr::get(ctx, choice.getCut())), named("step", step),
                        named("finish", end), named("option", choice)});
        if (g.prefix && c.getExperts() == tile::Experts::routed &&
            c.getEpilogue() == tile::Finish::swiglu)
          program(c.getSymName(), {weight});
        if (c.getTokens() == tile::Tokens::all)
          program(c.getSymName(), {weight, continuous ? contiguous : act, step, end});
      }
      for (auto s : layer.getOps<tile::Select>()) {
        int64_t e = dim(schema::E);
        auto impl =
            registry.select("jq_warp.select", {text("score", graph::stringifyScore(s.getScore()))},
                            {}, s.getK(), e);
        if (!impl)
          return impl.takeError();
        auto entry = opcode("choose", RoleKind::compute, Action::select,
                            g.replica ? Scope::cta : Scope::gpu, ref(string(*impl, "name")),
                            {number("MaxPerLane", integer(*impl, "max_e") / warpSize),
                             number("MaxK", integer(*impl, "max_k"))});
        program(s.getSymName(), {entry});
        placements.push_back(tile::SelectPlaceAttr::get(
            ctx, g.replica ? tile::SelectPlace::replicated : tile::SelectPlace::distributed));
      }
      if (!diagnostic.empty())
        return llvm::createStringError("%s", diagnostic.c_str());
    }
    if (maxPartial) {
      b.setInsertionPointToEnd(&layer.getBody().front());
      createOp<tile::Buffer>(
          b, loc,
          {name("fragments"),
           named("kind", tile::BufferKindAttr::get(ctx, tile::BufferKind::partials)),
           named("dims", b.getArrayAttr({b.getI64IntegerAttr(maxPartial)})),
           named("dtype", TypeAttr::get(b.getF32Type()))});
    }
    for (auto s : layer.getOps<tile::Select>())
      s.setPlacementAttr(b.getArrayAttr(placements));
    return llvm::Error::success();
  }
};
} // namespace
llvm::Error lowerObjects(tile::Layer layer, const TargetSpec &t, const DeviceInfo &d,
                         const Policy &p, OpRegistry &registry, const CostModel &cost) {
  return Lowering{layer,
                  t,
                  d,
                  p,
                  registry,
                  cost,
                  OpBuilder(layer),
                  layer.getLoc(),
                  layer.getContext(),
                  layer.getDtype().isBF16() ? "bf16" : "f16"}
      .lower();
}
} // namespace jq
