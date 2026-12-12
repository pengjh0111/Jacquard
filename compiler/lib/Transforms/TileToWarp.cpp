#include "jq/Dialect/Graph/Graph.h"
#include "jq/Dialect/Tile/Tile.h"
#include "jq/Dialect/Warp/Warp.h"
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
class WarpBuilder {
public:
  WarpBuilder(tile::Layer layer, const Policy &policy, const Derived &d, const TargetSpec &target,
              DictionaryAttr targetAttr, ArrayAttr entries)
      : layer(layer), b(layer.getContext()), loc(layer.getLoc()), policy(policy), d(d),
        target(target), registry(entries, targetAttr),
        dtype(layer.getDtype().isBF16() ? "bf16" : "f16") {}

  llvm::Error lower() {
    auto detail =
        (" (mma.family=" + target.mma.family + ", a=" + dtype + ", b=" + dtype + ", acc=f32)")
            .str();
    if (!llvm::is_contained(target.mma.operandSources, std::string("ss")) ||
        !llvm::any_of(target.mma.kinds, [&](const auto &kind) {
          return kind.a == dtype && kind.b == dtype && kind.acc == "f32";
        }))
      return llvm::createStringError("no registered op for jq_tile.mma%s", detail.c_str());
    auto choice =
        registry.select("mma_chain_ss", "jq_tile.mma", {text("T", dtype), text("Acc", "f32")},
                        layer.getTemplates(), 0, 0, detail);
    if (!choice)
      return choice.takeError();
    mma = *choice;
    auto rows = mma.getAs<IntegerAttr>("rows_per_wg");
    if (!rows || d.bm != rows.getInt() * policy.warps.computeWgs)
      return llvm::createStringError(
          "BM=%lld does not match registered rows_per_wg=%lld × compute_wgs=%lld", (long long)d.bm,
          (long long)(rows ? rows.getInt() : 0), (long long)policy.warps.computeWgs);
    if (policy.pipeline.weightStages < 2 || policy.pipeline.actStages < 2)
      return llvm::createStringError(
          "weight_stages=%lld and act_stages=%lld must each be at least 2",
          (long long)policy.pipeline.weightStages, (long long)policy.pipeline.actStages);
    bool hasTopk = false;
    layer.walk([&](tile::TopkSelect) { hasTopk = true; });
    if (hasTopk && d.nMax % policy.tokens.topkTask != 0)
      return llvm::createStringError("topk_task=%lld must divide token block Nmax=%lld",
                                     (long long)policy.tokens.topkTask, (long long)d.nMax);
    auto plan = registry.select("plan_moe", "jq_tile.route_plan");
    if (!plan)
      return plan.takeError();
    auto &body = layer.getBody().front();
    for (auto op : body.getOps<tile::RoutePlan>())
      op->setAttr("registry", *plan);
    b.setInsertionPointToStart(&body);
    makeConfig();
    for (auto f : llvm::make_early_inc_range(body.getOps<tile::Family>()))
      if (auto error = makeFamily(f))
        return error;
    return llvm::Error::success();
  }

private:
  NamedAttribute attr(llvm::StringRef key, Attribute value) { return b.getNamedAttr(key, value); }
  NamedAttribute num(llvm::StringRef key, int64_t value) {
    return attr(key, b.getI64IntegerAttr(value));
  }
  NamedAttribute text(llvm::StringRef key, llvm::StringRef value) {
    return attr(key, b.getStringAttr(value));
  }
  FlatSymbolRefAttr symbol(llvm::StringRef name) {
    return FlatSymbolRefAttr::get(b.getContext(), name);
  }
  NamedAttribute ref(llvm::StringRef key, llvm::StringRef name) { return attr(key, symbol(name)); }
  DictionaryAttr dict(llvm::ArrayRef<NamedAttribute> attrs) { return b.getDictionaryAttr(attrs); }

  void makeConfig() {
    auto warps = d.threads / warpSize;
    auto config = createOp<warp::Config>(b, loc, {text("sym_name", "cfg0"), num("warps", warps)},
                                         {}, {}, true);
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(&config.getBody().front());
      auto role = [&](llvm::StringRef name, warp::RoleKind kind, int first, int last,
                      int64_t registers) {
        createOp<warp::Role>(b, loc,
                             {text("sym_name", name),
                              attr("kind", warp::RoleKindAttr::get(b.getContext(), kind)),
                              num("begin", first), num("end", last), num("regs", registers)});
      };
      role("controller", warp::RoleKind::controller, 0, 1, d.producerRegs);
      role("wload", warp::RoleKind::memory, 1, 2, d.producerRegs);
      role("aload", warp::RoleKind::memory, 2, 3, d.producerRegs);
      role("spare", warp::RoleKind::idle, 3, warpsPerGroup, d.producerRegs);
      role("compute", warp::RoleKind::compute, warpsPerGroup, warps, d.computeRegs);
    }
    auto channel = [&](llvm::StringRef name, int64_t stages, int64_t bytes,
                       llvm::StringRef producer, llvm::ArrayRef<Attribute> consumers,
                       int64_t arrivals, warp::Fill fill) {
      createOp<warp::Channel>(
          b, loc,
          {text("sym_name", name), num("stages", stages), num("slot_bytes", bytes),
           ref("producer", producer), attr("consumers", b.getArrayAttr(consumers)),
           num("arrivals", arrivals), attr("fill", warp::FillAttr::get(b.getContext(), fill))});
    };
    channel("tasks", policy.pipeline.taskSlots, 64, "controller",
            {symbol("wload"), symbol("aload"), symbol("compute")}, warps - warpsPerGroup + 2,
            warp::Fill::st_shared);
    channel("wst", policy.pipeline.weightStages, d.bm * policy.tile.bkBytes, "wload",
            {symbol("compute")}, warps - warpsPerGroup, warp::Fill::tma);
    channel("ast", policy.pipeline.actStages, d.nMax * policy.tile.bkBytes, "aload",
            {symbol("compute")}, warps - warpsPerGroup, warp::Fill::cp_async);
  }

  warp::RoleBody role(warp::Family family, llvm::StringRef name) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToEnd(&family.getBody().front());
    return createOp<warp::RoleBody>(b, loc, {ref("role", name)}, {}, {}, true);
  }

  void call(DictionaryAttr op, DictionaryAttr params, DictionaryAttr args) {
    createOp<warp::Call>(b, loc,
                         {ref("callee", string(op, "name")), attr("registry", op),
                          attr("params", params), attr("args", args)});
  }

  void waits(tile::Family source) {
    for (auto wait : source.getBody().front().getOps<tile::Wait>())
      createOp<warp::WaitEvent>(b, loc, wait->getAttrs());
  }

  void notifications(tile::Family source) {
    for (auto notify : source.getBody().front().getOps<tile::Notify>()) {
      createOp<warp::Barrier>(b, loc, {ref("role", "compute")});
      createOp<warp::Notify>(b, loc, notify->getAttrs());
    }
  }

  llvm::Error makeFamily(tile::Family source) {
    auto &ops = source.getBody().front();
    bool isMma = !ops.getOps<tile::Mma>().empty();
    auto name = source.getFamilyName();
    llvm::SmallVector<Attribute> args;
    using warp::ArgKind;
    auto append = [&](ArgKind kind, StringAttr name = {}) {
      args.push_back(warp::ArgAttr::get(b.getContext(), kind, name));
    };
    for (auto v : source.getDomain().getAsRange<tile::VarAttr>()) {
      switch (v.getKind()) {
      case tile::ExtentKind::static_:
      case tile::ExtentKind::token_blocks:
        append(ArgKind::var, v.getName());
        break;
      case tile::ExtentKind::chains:
        append(ArgKind::slot0);
        break;
      case tile::ExtentKind::token_tasks:
        append(ArgKind::t0);
        append(ArgKind::count);
        break;
      }
    }
    if (isMma)
      append(ArgKind::len);
    for (auto load : ops.getOps<tile::LoadW>())
      if (load.getKRange().getKind() == tile::KRangeKind::split) {
        append(ArgKind::kb0);
        append(ArgKind::nkb);
      }
    if (args.size() > 12)
      return llvm::createStringError("@%s: %zu task arguments exceed TaskDesc capacity 12",
                                     name.str().c_str(), args.size());
    b.setInsertionPoint(source);
    auto variants = isMma ? layer.getTemplates() : ArrayRef<int64_t>{};
    auto program = createOp<warp::Family>(
        b, loc,
        {text("family_name", name), ref("config", "cfg0"), attr("domain", source.getDomain()),
         attr("variants", b.getDenseI64ArrayAttr(variants)), attr("args", b.getArrayAttr(args))},
        {}, {}, true);
    if (isMma) {
      if (!llvm::hasSingleElement(ops.getOps<tile::LoadW>()) ||
          !llvm::hasSingleElement(ops.getOps<tile::Gather>()) ||
          !llvm::hasSingleElement(ops.getOps<tile::Epilogue>()) ||
          !llvm::hasSingleElement(ops.getOps<tile::Store>()))
        return llvm::createStringError(
            "@%s: expected exactly one load_w, gather, epilogue and store", name.str().c_str());
      if (auto error = makeMma(program, source))
        return error;
    } else {
      auto compute = role(program, "compute");
      b.setInsertionPointToStart(&compute.getBody().front());
      waits(source);
      if (auto topk = llvm::dyn_cast<tile::TopkSelect>(ops.back()); topk) {
        if (auto error = makeTopk(topk))
          return error;
      } else if (auto topks = ops.getOps<tile::TopkSelect>(); !topks.empty()) {
        if (auto error = makeTopk(*topks.begin()))
          return error;
      } else if (auto combines = ops.getOps<tile::Combine>(); !combines.empty()) {
        auto selected = registry.select("combine_rows", "jq_tile.combine", {text("T", dtype)});
        if (!selected)
          return selected.takeError();
        call(*selected, dict({text("T", dtype)}), dict((*combines.begin())->getAttrs()));
      } else {
        return llvm::createStringError("@%s: no route operation", name.str().c_str());
      }
      notifications(source);
    }
    source.erase();
    return llvm::Error::success();
  }

  llvm::Error makeTopk(tile::TopkSelect topk) {
    auto score = topk.getScoreAttr();
    auto dims = layer.getDims();
    auto k = integer(dims, schema::K), e = integer(dims, schema::E);
    auto detail = " (top_k=" + std::to_string(k) + ", E=" + std::to_string(e) + ")";
    auto selected =
        registry.select("topk_select", "jq_tile.topk_select",
                        {text("score", graph::stringifyScore(score.getValue()))}, {}, k, e, detail);
    if (!selected)
      return selected.takeError();
    auto params = selected->getAs<DictionaryAttr>("params");
    call(*selected,
         dict({attr("MaxPerLane", params.getAs<ArrayAttr>("MaxPerLane")[0]),
               attr("MaxK", params.getAs<ArrayAttr>("MaxK")[0])}),
         dict(topk->getAttrs()));
    return llvm::Error::success();
  }

  llvm::Error makeMma(warp::Family program, tile::Family source) {
    auto &ops = source.getBody().front();
    auto load = *ops.getOps<tile::LoadW>().begin();
    auto gather = *ops.getOps<tile::Gather>().begin();
    auto epilogue = *ops.getOps<tile::Epilogue>().begin();
    auto store = *ops.getOps<tile::Store>().begin();
    auto weights = registry.select(
        "tma_load_tile", "jq_tile.load_w",
        {text("T", dtype), num(schema::BM, d.bm), num("BK_bytes", policy.tile.bkBytes)});
    if (!weights)
      return weights.takeError();
    auto acts = registry.select("gather_rows", "jq_tile.gather",
                                {text("T", dtype), num("BK_bytes", policy.tile.bkBytes)},
                                layer.getTemplates());
    if (!acts)
      return acts.takeError();
    bool swiglu = epilogue.getKind() == tile::EpilogueKind::swiglu;
    auto epi = swiglu ? registry.select("epi_swiglu_store", "jq_tile.epilogue swiglu",
                                        {text("T", dtype)}, layer.getTemplates())
                      : registry.select("epi_store_f32", "jq_tile.epilogue identity", {},
                                        layer.getTemplates());
    if (!epi)
      return epi.takeError();
    auto buffer = layer.lookupSymbol<tile::Buffer>(load.getBuffer());
    if (!buffer || buffer.getKind() != tile::BufferKind::weight || buffer.getDims().empty())
      return llvm::createStringError("load_w: expected weight buffer @%s",
                                     load.getBuffer().str().c_str());
    auto dims = buffer.getDims();
    int64_t cols = llvm::cast<IntegerAttr>(dims[dims.size() - 1]).getInt();
    if (cols % d.bk)
      return llvm::createStringError("load_w @%s: columns %lld not divisible by BK=%lld",
                                     load.getBuffer().str().c_str(), (long long)cols,
                                     (long long)d.bk);
    NamedAttrList range({attr("k_range", load.getKRange()), num("blocks", cols / d.bk)});
    auto loop = [&](warp::RoleBody body) {
      b.setInsertionPointToEnd(&body.getBody().front());
      auto k = createOp<warp::ForK>(b, loc, range.getAttrs(), {}, {}, true);
      b.setInsertionPointToEnd(&k.getBody().front());
    };
    auto wload = role(program, "wload");
    loop(wload);
    createOp<warp::PutEnter>(b, loc, {ref("channel", "wst")});
    call(*weights, dict({text("T", dtype), num(schema::BM, d.bm), num(schema::BK, d.bk)}),
         dict(load->getAttrs()));
    createOp<warp::PutExit>(b, loc,
                            {ref("channel", "wst"), num("tx_bytes", d.bm * policy.tile.bkBytes)});

    auto aload = role(program, "aload");
    b.setInsertionPointToEnd(&aload.getBody().front());
    waits(source);
    loop(aload);
    createOp<warp::PutEnter>(b, loc, {ref("channel", "ast")});
    call(*acts, dict({text("T", dtype), text("N", "n"), num(schema::BK, d.bk)}),
         dict(gather->getAttrs()));
    createOp<warp::PutExit>(b, loc, {ref("channel", "ast")});

    auto compute = role(program, "compute");
    b.setInsertionPointToEnd(&compute.getBody().front());
    auto params = dict({text("T", dtype), num("BMw", d.bmw), text("N", "n")});
    createOp<warp::ChainBegin>(
        b, loc,
        {ref("callee", string(mma, "name")), attr("registry", mma), attr("params", params)});
    loop(compute);
    createOp<warp::ChainStep>(b, loc, {ref("weights", "wst"), ref("acts", "ast")});
    b.setInsertionPointToEnd(&compute.getBody().front());
    createOp<warp::ChainEnd>(b, loc, {});
    call(*epi, params, dict(store->getAttrs()));
    notifications(source);
    return llvm::Error::success();
  }

  tile::Layer layer;
  OpBuilder b;
  Location loc;
  const Policy &policy;
  const Derived &d;
  const TargetSpec &target;
  OpRegistry registry;
  llvm::StringRef dtype;
  DictionaryAttr mma;
};

class TileToWarp : public impl::TileToWarpBase<TileToWarp> {
public:
  void runOnOperation() override {
    if (auto error = run()) {
      getOperation().emitError() << "jq-tile-to-warp: " << llvm::toString(std::move(error));
      signalPassFailure();
    }
  }

private:
  llvm::Error run() {
    auto module = getOperation();
    auto targetAttr = module->getAttrOfType<DictionaryAttr>("jq.target");
    auto target = TargetSpec::read(targetAttr, "jq.target");
    if (!target)
      return target.takeError();
    auto device = DeviceInfo::read(module->getAttrOfType<DictionaryAttr>("jq.device"), "jq.device");
    if (!device)
      return device.takeError();
    auto policy = Policy::read(module->getAttrOfType<DictionaryAttr>("jq.policy"), "jq.policy");
    if (!policy)
      return policy.takeError();
    auto ops = module->getAttrOfType<ArrayAttr>("jq.ops");
    for (auto layer : module.getOps<tile::Layer>()) {
      auto dims = layer.getDims();
      std::optional<int64_t> shared;
      if (dims.get(schema::Is))
        shared = integer(dims, schema::Is);
      LayerShape shape{integer(dims, schema::H),
                       integer(dims, schema::I),
                       integer(dims, schema::E),
                       integer(dims, schema::K),
                       shared,
                       layer.getDtype(),
                       layer.getBuckets()};
      auto d = Derived::compute(shape, *target, *device, *policy);
      if (!d)
        return d.takeError();
      if (auto error = WarpBuilder(layer, *policy, *d, *target, targetAttr, ops).lower())
        return error;
    }
    return llvm::Error::success();
  }
};
} // namespace
} // namespace jq
