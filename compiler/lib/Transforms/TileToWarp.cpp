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
using namespace warp;
class TileToWarp : public impl::TileToWarpBase<TileToWarp> {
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
    auto layer = *module.getOps<tile::Layer>().begin();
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
    auto config = createOp<Config>(
        b, loc,
        {sym("workers"), num("warps", c.threads / warpSize), num("threads", c.threads),
         num("warpgroups", c.groups), num("register_pool", *limits->getInteger("registers")),
         num("smem_limit", *limits->getInteger("smem")),
         named("choices", b.getDictionaryAttr({num("page_k", c.pageK)}))},
        {}, {}, true);
    b.setInsertionPointToEnd(&config.getBody().front());
    SmallVector<Attribute> simt, mma;
    int64_t index = 0;
    std::string problem;
    auto add = [&](WorkKind kind, Executor executor, StringRef micro,
                   ArrayRef<NamedAttribute> params = {}, int64_t n = 0) {
      bool select = kind == WorkKind::select;
      auto impl =
          registry.select(micro, params, {}, select ? integer(layer.getDims(), schema::K) : 0,
                          select ? integer(layer.getDims(), schema::E) : 0);
      if (!impl) {
        auto msg = llvm::toString(impl.takeError());
        if (problem.empty())
          problem = msg;
        return ref("unresolved");
      }
      auto name = stringifyWorkKind(kind).str() + std::to_string(index);
      auto attrs = NamedAttrList(params);
      if (n)
        attrs.set("strategy", b.getStringAttr("table"));
      createOp<WorkType>(b, loc,
                         {sym(name), named("kind", WorkKindAttr::get(ctx, kind)),
                          named("executor", ExecutorAttr::get(ctx, executor)),
                          num("regs", std::max<int64_t>(1, n / 2)), num("smem", 0),
                          named("impl", ref(string(*impl, "name"))), num("cost_index", index++),
                          named("params", attrs.getDictionary(ctx))});
      auto id = ref(name);
      (executor == Executor::warpgroup ? mma : simt).push_back(id);
      return id;
    };
    auto dtype = str("T", "bf16");
    if (layer.getMode() == graph::Mode::internal)
      add(WorkKind::route, c.routeMma ? Executor::warpgroup : Executor::warp,
          c.routeMma ? "jq_warp.router.mma" : "jq_warp.router.rows", {dtype});
    add(WorkKind::select, Executor::warp, "jq_warp.select");
    auto load = add(WorkKind::wload, Executor::thread, "jq_warp.fill.weight",
                    {dtype, num("Rows", target->mma.m), num("PageK", c.pageK)});
    for (auto index : {"token", "pair"})
      add(WorkKind::aload, Executor::warp, "jq_warp.fill.act",
          {dtype, num("BK_bytes", panelBytes), str("index", index)});
    add(WorkKind::permute, Executor::warp, "jq_warp.permute");
    for (auto &v : *c.document.getObject("compile")->getArray("variants")) {
      auto n = *v.getAsObject()->getInteger("N");
      auto states = *v.getAsObject()->getInteger("S");
      add(WorkKind::chain, Executor::warpgroup, "jq_warp.step",
          {dtype, num("M", target->mma.m), num("N", n), num("S", states)}, n * states);
    }
    add(WorkKind::combine, Executor::warp, "jq_warp.reduce.combine", {dtype});
    add(WorkKind::control, Executor::warp, "jq_warp.worker");
    if (!problem.empty())
      return llvm::createStringError("%s", problem.c_str());
    createOp<Pool>(b, loc,
                   {num("slot_bytes", c.slotBytes), num("max_slots", c.slots),
                    num("page_activation", c.actBytes),
                    num("fixed_bytes", c.smem - c.slots * c.slotBytes - c.actBytes * c.actSlots -
                                           c.residentBytes)});
    SmallVector<Attribute> allowed;
    mma.push_back(load);
    for (int g = 0; g < c.groups; ++g)
      allowed.push_back(b.getArrayAttr(c.mmaMask & (1 << g) ? mma : simt));
    for (auto &caps : {c.caps, c.streamCaps}) {
      if (caps.empty())
        continue;
      createOp<Mode>(
          b, loc,
          {sym(caps == c.caps ? "compute" : "stream"), named("caps", b.getDenseI64ArrayAttr(caps)),
           named("allowed", b.getArrayAttr(allowed)), num("slots", c.slots),
           num("activation_bytes", c.actBytes * c.actSlots + c.residentBytes),
           num("reserved_slots", c.reserve), num("reserved_activation", c.reserveAct * c.actBytes),
           num("mma_inflight", c.inflight)});
    }
    SmallVector<Attribute> deps;
    auto place = [&](FlatSymbolRefAttr source) {
      createOp<StaticLease>(b, loc,
                            {named("source", source),
                             named("placement", b.getDictionaryAttr({num("workers", c.workers)}))});
    };
    if (c.prefix)
      place(load);
    for (bool shared : {true, false}) {
      if (shared && !layer.getDims().get(schema::Is))
        continue;
      for (auto projection : {Projection::w13, Projection::w2}) {
        auto name = (shared ? "static_" : "routed_") + stringifyProjection(projection).str();
        NamedAttrList attrs({sym(name), named("projection", ProjectionAttr::get(ctx, projection)),
                             named("after", b.getArrayAttr(deps)),
                             num("split_index", c.targetOffset()),
                             num("snap_index", Capabilities::Sigma)});
        if (shared)
          attrs.append("is_static", b.getUnitAttr());
        createOp<LeaseLine>(b, loc, attrs.getAttrs());
        if (shared)
          place(ref(name));
        deps.assign(1, ref(name));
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
