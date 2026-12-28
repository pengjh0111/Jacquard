#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/Capabilities.h"
#include "jq/Support/Derived.h"
#include "jq/Support/IR.h"
#include "jq/Support/OpRegistry.h"
#include "jq/Support/Schema.h"
#include "jq/Transforms/Passes.h"
using namespace mlir;
namespace jq {
#define GEN_PASS_DEF_TILETOWARP
#include "jq/Transforms/Passes.h.inc"
namespace {
using namespace heddle::warp;
struct TileToWarp : impl::TileToWarpBase<TileToWarp> {
  using Base::Base;
  void runOnOperation() override {
    if (auto err = lower()) {
      getOperation().emitError("jq-tile-to-warp: ") << llvm::toString(std::move(err));
      signalPassFailure();
    }
  }
  llvm::Error lower() {
    auto module = getOperation();
    auto attr = module->getAttrOfType<DictionaryAttr>("jq.target");
    auto target = TargetSpec::read(attr, "jq.target");
    if (!target)
      return target.takeError();
    auto cfg = Capabilities::from(module);
    if (!cfg)
      return cfg.takeError();
    auto &c = *cfg;
    auto *limits = c.document.getObject("limits");
    auto layer = *module.getOps<heddle::tileview::Layer>().begin();
    OpRegistry registry(module->getAttrOfType<ArrayAttr>("jq.ops"), attr, *target);
    auto ctx = &getContext();
    OpBuilder b(ctx);
    auto loc = layer.getLoc();
    b.setInsertionPointToEnd(&layer.getBody().front());
    auto named = [&](StringRef k, Attribute v) { return b.getNamedAttr(k, v); };
    auto num = [&](StringRef k, int64_t v) { return named(k, b.getI64IntegerAttr(v)); };
    auto str = [&](StringRef k, StringRef v) { return named(k, b.getStringAttr(v)); };
    auto sym = [&](StringRef name) { return str("sym_name", name); };
    auto ref = [&](StringRef name) { return FlatSymbolRefAttr::get(ctx, name); };
    auto config = createOp<Config>(b, loc,
                                   {sym("workers"), num("warps", c.threads / warpSize),
                                    num("threads", c.threads), num("warpgroups", c.groups),
                                    num("register_pool", *limits->getInteger("registers")),
                                    num("smem_limit", *limits->getInteger("smem"))},
                                   {}, {}, true);
    if (probeSingleRow > 3)
      return llvm::createStringError("probe-single-row=%u exceeds the two projection bits",
                                     unsigned(probeSingleRow));
    if (probeSingleRow)
      config->setAttr("probe_single_row", b.getI64IntegerAttr(probeSingleRow));
    bool boundDot = false;
    b.setInsertionPointToEnd(&config.getBody().front());
    SmallVector<Attribute> simt, mma, pair;
    int64_t index = 0;
    std::string problem;
    std::string element;
    llvm::raw_string_ostream os(element);
    layer.getDtype().print(os);
    auto dtype = str("T", element);
    auto weight = registry.select(
        "warp.fill.weight", {dtype, num("Rows", target->mma.m), num("PageK", c.pageK)}, {}, 0, 0);
    if (!weight)
      return weight.takeError();
    auto pick = registry.select("warp.select", {}, {}, integer(layer.getDims(), schema::K),
                                integer(layer.getDims(), schema::E));
    if (!pick)
      return pick.takeError();
    if (layer.getMode() == heddle::dynamic_graph::Mode::internal) {
      for (bool mma : {false, true}) {
        if (!(mma ? c.routeMma : c.routeRows))
          continue;
        auto route =
            registry.select(mma ? "warp.router.mma" : "warp.router.rows", {dtype}, {}, 0, 0);
        if (!route)
          return route.takeError();
      }
    }
    for (auto index : {"token", "pair"}) {
      auto fill = registry.select(
          "warp.fill.act", {dtype, num("BK_bytes", panelBytes), str("index", index)}, {}, 0, 0);
      if (!fill)
        return fill.takeError();
    }
    auto add = [&](WorkKind kind, Executor executor, StringRef micro,
                   ArrayRef<NamedAttribute> params = {}, int64_t n = 0,
                   ChainShape family = ChainShape::row) {
      auto impl = registry.select(micro, params, {}, 0, 0);
      if (!impl) {
        auto msg = llvm::toString(impl.takeError());
        if (problem.empty())
          problem = msg;
        return ref("unresolved");
      }
      auto name = stringifyWorkKind(kind).str() + std::to_string(index);
      auto attrs = NamedAttrList(params);
      if (n) {
        attrs.set("shape", ChainShapeAttr::get(ctx, family));
        auto &feed = *c.document.getObject("runtime")->getObject("tables")->getArray("feed");
        attrs.set("supply", SupplyAttr::get(ctx, *symbolizeSupply(*feed[index].getAsString())));
        attrs.set("weight_impl", ref(string(*weight, "name")));
        if (probeSingleRow && family == ChainShape::row && n == 8 &&
            cast<IntegerAttr>(attrs.get("S")).getInt() == 1) {
          auto single = registry.select("warp.single_row", params, {}, 0, 0);
          if (!single) {
            problem = llvm::toString(single.takeError());
            return ref("unresolved");
          }
          attrs.set("single_row_impl", ref(string(*single, "name")));
          boundDot = true;
        }
      }
      createOp<WorkType>(b, loc,
                         {sym(name), named("kind", WorkKindAttr::get(ctx, kind)),
                          named("executor", ExecutorAttr::get(ctx, executor)),
                          num("regs", std::max<int64_t>(1, n / 2)), num("smem", 0),
                          named("impl", ref(string(*impl, "name"))), num("cost_index", index++),
                          named("params", attrs.getDictionary(ctx))});
      auto id = ref(name);
      (executor == Executor::pair        ? pair
       : executor == Executor::warpgroup ? mma
                                         : simt)
          .push_back(id);
      return id;
    };
    SmallVector<Attribute> consumers;
    SmallVector<int64_t> rows, tokens;
    for (auto &v : *c.document.getObject("compile")->getArray("variants")) {
      auto n = *v.getAsObject()->getInteger("N");
      auto states = *v.getAsObject()->getInteger("S");
      auto family = *symbolizeChainShape(*v.getAsObject()->getString("family"));
      auto executor = family == ChainShape::share_weight || family == ChainShape::share_activation
                          ? Executor::pair
                          : Executor::warpgroup;
      consumers.push_back(add(WorkKind::chain, executor, "warp.step",
                              {dtype, num("M", target->mma.m), num("N", n), num("S", states)},
                              n * states, family));
      rows.push_back(family == ChainShape::token
                         ? n
                         : target->mma.m * states *
                               (family == ChainShape::share_activation ? 2 : 1));
      tokens.push_back(family == ChainShape::token
                           ? target->mma.m
                           : n * (family == ChainShape::share_weight ? 2 : 1));
    }
    if (probeSingleRow && !boundDot)
      return llvm::createStringError("probe-single-row=%u needs a registered row8 S1 candidate: %s",
                                     unsigned(probeSingleRow), problem.c_str());
    auto suppliers = consumers;
    suppliers.push_back(add(WorkKind::feed, Executor::warp, "warp.feed"));
    auto combine = add(WorkKind::combine, Executor::warp, "warp.reduce.combine", {dtype});
    pair.push_back(combine);
    auto control = add(WorkKind::control, Executor::warp, "warp.worker");
    pair.push_back(control);
    suppliers.push_back(control);
    if (!problem.empty())
      return llvm::createStringError("%s", problem.c_str());
    createOp<Pool>(b, loc,
                   {num("slot_bytes", c.slotBytes), num("max_slots", c.slots),
                    num("page_activation", c.actBytes),
                    num("fixed_bytes",
                        c.smem - c.slots * c.slotBytes - c.actBytes * c.actSlots - c.residentBytes),
                    named("page_k", b.getDenseI64ArrayAttr({c.pageK, c.downK})),
                    num("depth", c.depth), num("unit_bytes", c.unitBytes),
                    num("full_arrivals", warpSize + 1), num("empty_arrivals", 2 * warpsPerGroup),
                    num("initial_phase", 0), named("suppliers", b.getArrayAttr(suppliers)),
                    named("consumers", b.getArrayAttr(consumers)),
                    named("weight_rows", b.getDenseI64ArrayAttr(rows)),
                    named("token_rows", b.getDenseI64ArrayAttr(tokens))});
    mma.append(simt.begin(), simt.end());
    auto emitMode = [&](const auto &caps, StringRef name, bool together) {
      if (caps.empty())
        return;
      SmallVector<Attribute> allowed;
      auto &groups = *c.document.getObject("compile")->getArray("combine_groups");
      for (auto [i, cap] : llvm::enumerate(caps)) {
        auto list = together ? pair : cap >= c.registers ? mma : simt;
        if (!*groups[i].getAsInteger())
          llvm::erase(list, combine);
        allowed.push_back(b.getArrayAttr(list));
      }
      createOp<Mode>(b, loc,
                     {sym(name), named("caps", b.getDenseI64ArrayAttr(caps)),
                      named("allowed", b.getArrayAttr(allowed)), num("slots", c.slots),
                      num("activation_bytes", c.actBytes * c.actSlots + c.residentBytes),
                      num("reserved_slots", c.reserve),
                      num("reserved_activation", c.reserveAct * c.actBytes),
                      num("mma_inflight", c.inflight)});
    };
    emitMode(c.caps, "compute", false);
    emitMode(c.streamCaps, "stream", false);
    if (c.paired())
      emitMode(c.caps, "pair", true);
    auto records = layer.getOps<heddle::tileview::Plan>();
    if (!llvm::hasSingleElement(records) ||
        (*records.begin()).getRecordStride() != uint64_t(c.recordStride))
      return llvm::createStringError("inconsistent tileview record stride");
    using heddle::tileview::Contract;
    using heddle::tileview::Experts;
    using heddle::tileview::Finish;
    using heddle::tileview::Goal;
    Contract sources[2], readers[2];
    DenseI64ArrayAttr reads;
    int64_t bands = 0;
    for (auto dep : layer.getOps<heddle::tileview::Dep>()) {
      if (dep.getGoal() != Goal::expert_rows && dep.getGoal() != Goal::shared_rows)
        continue;
      bool shared = dep.getGoal() == Goal::shared_rows;
      auto producer = layer.lookupSymbol<Contract>(dep.getSource());
      auto reader = layer.lookupSymbol<Contract>(dep.getSink());
      if (sources[shared] || !producer || !reader || producer.getRecords() != reader.getRecords() ||
          producer.getEpilogue() != Finish::swiglu ||
          reader.getEpilogue() != (shared ? Finish::shared_slot : Finish::weighted_slot) ||
          producer.getExperts() != reader.getExperts() ||
          (producer.getExperts() == Experts::routed) == shared ||
          producer.getRows() != reader.getDepth() * 2)
        return llvm::createStringError("tileview.dep: inconsistent projection pair for %s",
                                       dep.getBuffer().str().c_str());
      auto weight = layer.lookupSymbol<heddle::tileview::Buffer>(producer.getWeights());
      if (weight.getLayout()->getGroup() != target->mma.accRowPairStride)
        return llvm::createStringError(
            "tileview.buffer: gate/up interleave group does not match target stride %lld",
            (long long)target->mma.accRowPairStride);
      if (!shared) {
        if (!dep.getBandChannels() || *dep.getBandChannels() != target->mma.m / 2 ||
            reader.getDepth() % *dep.getBandChannels())
          return llvm::createStringError("tileview.dep: invalid or duplicate hidden band coverage");
        reads = dep.getReadRangesAttr();
        if (reads) {
          auto parts = reads.size() / 2;
          auto pages = reader.getDepthAttr().getInt() / c.downK;
          if (parts > c.maxParts || parts > pages)
            return llvm::createStringError(
                "tileview.dep read_ranges exceeds max_parts or page capacity");
          for (int64_t j = 1; j <= parts; ++j)
            if (reads[2 * j - 1] != (j * pages / parts) * c.downK)
              return llvm::createStringError(
                  "tileview.dep read_ranges does not match equal page cuts");
        }
        bands = c.sliced ? reader.getDepth() / int64_t(*dep.getBandChannels()) : 0;
      }
      sources[shared] = producer;
      readers[shared] = reader;
    }
    if (!sources[0] || bool(sources[1]) != bool(layer.getDims().get(schema::Is)))
      return llvm::createStringError("tileview.dep: missing projection pair");
    llvm::DenseMap<Operation *, FlatSymbolRefAttr> lines;
    auto place = [&](FlatSymbolRefAttr source) {
      createOp<StaticLease>(b, loc,
                            {named("source", source),
                             named("placement", b.getDictionaryAttr({num("workers", c.workers)}))});
    };
    for (auto projection : {Projection::w13, Projection::w2}) {
      for (bool shared : {true, false}) {
        if (!sources[shared])
          continue;
        auto name = (shared ? "static_" : "routed_") + stringifyProjection(projection).str();
        SmallVector<Attribute> deps;
        if (projection == Projection::w2)
          deps.push_back(lines.lookup(sources[shared]));
        NamedAttrList attrs({sym(name), named("projection", ProjectionAttr::get(ctx, projection)),
                             named("after", b.getArrayAttr(deps)),
                             num("split_index", c.targetOffset()),
                             num("snap_index", Capabilities::Sigma)});
        if (!shared) {
          attrs.append(num("record_stride", c.recordStride));
          if (projection == Projection::w2) {
            attrs.append(num("bands", bands));
            if (reads)
              attrs.append("read_ranges", reads);
          }
        }
        if (shared)
          attrs.append("is_static", b.getUnitAttr());
        createOp<LeaseLine>(b, loc, attrs.getAttrs());
        if (shared)
          place(ref(name));
        lines[projection == Projection::w13 ? sources[shared] : readers[shared]] = ref(name);
      }
    }
    createOp<Controller>(b, loc,
                         {num("count", c.controllers), num("table_index", c.controlOffset()),
                          num("phi", c.words[Capabilities::Phi])});
    return llvm::Error::success();
  }
};
} // namespace
} // namespace jq
