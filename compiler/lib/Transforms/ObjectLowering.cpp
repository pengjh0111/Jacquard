#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/Derived.h"
#include "jq/Support/OpRegistry.h"
#include "jq/Support/Schedule.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/FormatVariadic.h"

using namespace mlir;
namespace jq {
namespace {
using namespace warp;
struct Lowering {
  tile::Layer layer;
  StringRef step;
  DictionaryAttr buckets;
  OpRegistry &registry;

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
  void resources(Schedule g) {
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
    auto stepImpl = ref(step);
    int64_t maxPartial = 0;
    SmallVector<Attribute> placements;
    for (auto batch : layer.getBuckets()) {
      auto chosen = buckets.getAs<DictionaryAttr>(std::to_string(batch));
      if (!chosen)
        return llvm::createStringError("missing jq.schedule bucket %lld", (long long)batch);
      auto g = Schedule::read(chosen);
      code = 0;
      roles.clear();
      finishes.clear();
      b.setInsertionPointToEnd(&layer.getBody().front());
      NamedAttrList attrs({name("cfg" + std::to_string(batch)),
                           number("warps", g.threads / warpSize), named("choices", chosen)});
      if (g.realloc)
        attrs.append("realloc", b.getUnitAttr());
      auto config = createOp<Config>(b, loc, attrs.getAttrs(), {}, {}, true);
      b.setInsertionPointToEnd(&config.getBody().front());
      int index = 0;
      for (auto kind : {RoleKind::control, RoleKind::weight, RoleKind::act, RoleKind::aux}) {
        if (kind == RoleKind::aux && g.actWarps == 2)
          continue;
        int count = kind == RoleKind::act ? g.actWarps : 1;
        role(stringifyRoleKind(kind), kind, index, index + count, g.producerRegs);
        index += count;
      }
      role("compute", RoleKind::compute, index, g.threads / warpSize, g.computeRegs);
      resources(g);
      auto weight =
          opcode("load", RoleKind::weight, Action::fill, Scope::cta,
                 select("jq_warp.fill.weight",
                        {text("T", dtype), number("Rows", g.rows()), number("PageK", g.pageK)}));
      auto activation = [&](tile::ActsIndex index) {
        auto key = tile::stringifyActsIndex(index);
        auto impl = select(
            "jq_warp.fill.act",
            {text("T", dtype), number("BK_bytes", g.panel * g.elementBytes), text("index", key)});
        auto attr = tile::ActsIndexAttr::get(ctx, index);
        return opcode(index == tile::ActsIndex::pair ? "rows" : "gather", RoleKind::act,
                      Action::fill, Scope::cta, impl, {named("index", attr)});
      };
      auto act = activation(tile::ActsIndex::token);
      auto contiguous = activation(tile::ActsIndex::pair);
      auto step = opcode("step", RoleKind::compute, Action::step, Scope::wg, stepImpl,
                         {number("M", g.m), number("S", g.states)});
      opcode("wait", RoleKind::compute, Action::wait, Scope::gpu, select("jq_warp.counter"));
      if (g.claims)
        opcode("claim", RoleKind::compute, Action::claim, Scope::gpu, select("jq_warp.counter"));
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
        if (g.receive && g.cluster > 1) {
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
        auto choice = g.option(c);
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
llvm::Error lowerObjects(tile::Layer layer, DictionaryAttr schedule, OpRegistry &registry) {
  return Lowering{layer,
                  string(schedule, "step"),
                  schedule.getAs<DictionaryAttr>("buckets"),
                  registry,
                  OpBuilder(layer),
                  layer.getLoc(),
                  layer.getContext(),
                  layer.getDtype().isBF16() ? "bf16" : "f16"}
      .lower();
}
} // namespace jq
