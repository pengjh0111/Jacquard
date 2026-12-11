#include "jq/Dialect/Graph/Graph.h"
#include "jq/Dialect/Tile/Tile.h"
#include "jq/Support/Derived.h"
#include "jq/Support/IR.h"
#include "jq/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

using namespace mlir;

namespace jq {
#define GEN_PASS_DEF_GRAPHTOTILE
#include "jq/Transforms/Passes.h.inc"

namespace {
class TileBuilder {
public:
  TileBuilder(func::FuncOp func, graph::MoeLayer layer, const LayerShape &shape, const Derived &d,
              const Policy &policy)
      : func(func), graphLayer(layer), b(func), loc(layer.getLoc()), shape(shape), d(d),
        policy(policy) {}

  LogicalResult lower() {
    auto mode = graphLayer.getRouting().getMode();
    bool internal = mode == graph::Mode::internal;
    auto checkInput = [&](Value value, llvm::StringRef expected) -> LogicalResult {
      auto arg = llvm::dyn_cast<BlockArgument>(value);
      auto name =
          arg ? func.getArgAttrOfType<StringAttr>(arg.getArgNumber(), "jq.input") : StringAttr{};
      if (!name || name.getValue() != expected)
        return graphLayer.emitError("jq-graph-to-tile: expected input binding ") << expected;
      return success();
    };
    if (failed(checkInput(graphLayer.getX(), "x")) ||
        (!internal && (failed(checkInput(graphLayer.getIds(), "topk_ids")) ||
                       failed(checkInput(graphLayer.getWeights(), "topk_weights")))))
      return failure();
    if (func.getNumResults() != (internal ? 3u : 1u))
      return graphLayer.emitError("jq-graph-to-tile: unexpected function result count ")
             << func.getNumResults();
    constexpr const char *outputs[]{"out", "topk_ids", "topk_weights"};
    for (unsigned i = 0; i < func.getNumResults(); ++i) {
      auto name = outputs[i];
      auto actual = func.getResultAttrOfType<StringAttr>(i, "jq.output");
      if (!actual || actual.getValue() != name)
        return graphLayer.emitError("jq-graph-to-tile: expected output binding ") << name;
    }
    bool shared = shape.sharedIntermediate.has_value();
    int64_t h = shape.hidden, i = shape.intermediate, e = shape.experts, k = shape.topK;
    int64_t is = shape.sharedIntermediate.value_or(0);
    NamedAttrList dims({num("H", h), num("I", i), num("E", e), num("K", k), num("BM", d.bm),
                        num("BK", d.bk), num("Nmax", d.nMax), num("Bmax", d.bMax),
                        num("G13", d.g13), num("G2", d.g2)});
    if (internal) {
      dims.append(num("R", d.r));
      dims.append(num("S", d.s));
    }
    if (shared) {
      dims.append(num("Is", is));
      dims.append(num("G13s", d.g13s));
    }
    auto layer = createOp<tile::Layer>(b, loc,
                                       {s("sym_name", func.getSymName()),
                                        named("dims", dims.getDictionary(b.getContext())),
                                        named("dtype", TypeAttr::get(shape.dtype)),
                                        named("mode", graph::ModeAttr::get(b.getContext(), mode)),
                                        named("buckets", b.getDenseI64ArrayAttr(shape.buckets)),
                                        named("templates", b.getDenseI64ArrayAttr(d.templates))},
                                       {}, {}, true);
    b.setInsertionPointToEnd(&layer.getBody().front());
    auto tokens = b.getStringAttr("tokens");
    auto pairs = b.getStringAttr("pairs");
    Type f32 = b.getF32Type();
    buffer("x", "input", {tokens, n(h)}, shape.dtype);
    buffer("out", "output", {tokens, n(h)}, shape.dtype);
    buffer("topk_ids", internal ? "output" : "input", {tokens, n(k)}, b.getI32Type());
    buffer("topk_w", internal ? "output" : "input", {tokens, n(k)}, f32);
    for (auto [name, value] :
         {std::pair<llvm::StringRef, Value>{"w_router", graphLayer.getRouter()},
          {"w13", graphLayer.getW13()},
          {"w2", graphLayer.getW2()},
          {"ws13", graphLayer.getWs13()},
          {"ws2", graphLayer.getWs2()}}) {
      if (!value)
        continue;
      auto type = llvm::cast<graph::WeightType>(value.getType());
      auto arg = llvm::dyn_cast<BlockArgument>(value);
      auto param =
          arg ? func.getArgAttrOfType<StringAttr>(arg.getArgNumber(), "jq.param") : StringAttr{};
      if (!type.getLayout() || !param)
        return graphLayer.emitError("jq-graph-to-tile: missing weight layout or jq.param for ")
               << name;
      llvm::SmallVector<Attribute> dimensions;
      for (auto dim : type.getShape())
        dimensions.push_back(n(dim));
      buffer(name, "weight", dimensions, shape.dtype, type.getLayout(), param);
    }
    if (internal)
      buffer("partials", "workspace", {n(d.s), tokens, n(e)}, f32);
    buffer("h1", "workspace", {pairs, n(i)}, shape.dtype);
    if (shared)
      buffer("h1s", "workspace", {tokens, n(is)}, shape.dtype);
    Attribute stagingRows = shared ? b.getStringAttr("pairs + tokens") : pairs;
    buffer("staging", "workspace", {stagingRows, n(h)}, f32);

    createOp<tile::RoutePlan>(b, loc, {s("sym_name", "plan"), ref("buffer", "topk_ids")});
    auto tb = domain("tb", b.getStringAttr("token_blocks"));
    auto c = domain("c", b.getStringAttr("chains(e)"));
    auto expert = domain("e", n(e));
    auto dense = rows("dense", {"tb"});
    auto kAll = b.getDictionaryAttr({s("kind", "all")});
    if (internal) {
      auto split = b.getDictionaryAttr(
          {s("kind", "split"), s("var", "s"), num("size", policy.router.kblocksPerTask)});
      auto router = graphLayer.getRouting();
      mmaFamily("router", {domain("r", n(d.r)), domain("s", n(d.s)), tb}, "w_router", "x",
                "partials", dense, dense, "r", split, false, false);
      auto count = policy.tokens.topkTask;
      auto topk = family("topk", {tokenTask(count)});
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(&topk.getBody().front());
      createOp<tile::TopkSelect>(
          b, loc,
          {ref("partials", "partials"), ref("ids", "topk_ids"), ref("weights", "topk_w"),
           num("task_size", count), num("splits", d.s),
           named("score", graph::ScoreAttr::get(b.getContext(), *router.getScore())),
           named("renorm", b.getBoolAttr(*router.getRenorm())),
           named("logits_type", TypeAttr::get(router.getLogits()))});
    }
    if (shared)
      mmaFamily("shared_w13", {domain("g", n(d.g13s)), tb}, "ws13", "x", "h1s", dense, dense, "g",
                kAll, true, false);
    auto slots = rows("csr_slots", {"e", "c"});
    mmaFamily("w13", {expert, domain("g", n(d.g13)), c}, "w13", "x", "h1",
              rows("csr_tokens", {"e", "c"}), slots, "g", kAll, true, true);
    if (shared)
      mmaFamily("shared_w2", {domain("g", n(d.g2)), tb}, "ws2", "h1s", "staging", dense,
                rows("shared_rows", {"tb"}), "g", kAll, false, false);
    mmaFamily("w2", {expert, domain("g", n(d.g2)), c}, "w2", "h1", "staging", slots,
              rows("csr_pairs", {"e", "c"}), "g", kAll, false, true);

    auto combine = family("combine", {tokenTask(policy.tokens.combineTask)});
    b.setInsertionPointToStart(&combine.getBody().front());
    NamedAttrList combineAttrs({ref("staging", "staging"), ref("ids", "topk_ids"),
                                ref("weights", "topk_w"), ref("out", "out"),
                                num("task_size", policy.tokens.combineTask)});
    if (shared)
      combineAttrs.append(named("shared", b.getUnitAttr()));
    createOp<tile::Combine>(b, loc, combineAttrs.getAttrs());
    func.erase();
    return success();
  }

private:
  NamedAttribute named(llvm::StringRef key, Attribute value) { return b.getNamedAttr(key, value); }
  NamedAttribute s(llvm::StringRef key, llvm::StringRef value) {
    return named(key, b.getStringAttr(value));
  }
  IntegerAttr n(int64_t value) { return b.getI64IntegerAttr(value); }
  NamedAttribute num(llvm::StringRef key, int64_t value) { return named(key, n(value)); }
  NamedAttribute ref(llvm::StringRef key, llvm::StringRef value) {
    return named(key, FlatSymbolRefAttr::get(b.getContext(), value));
  }
  tile::RowsAttr rows(llvm::StringRef kind, llvm::ArrayRef<llvm::StringRef> indices) {
    return tile::RowsAttr::get(b.getContext(), kind, llvm::map_to_vector(indices, [&](auto index) {
                                 return b.getStringAttr(index);
                               }));
  }
  DictionaryAttr domain(llvm::StringRef var, Attribute extent) {
    return b.getDictionaryAttr({s("var", var), named("extent", extent)});
  }
  DictionaryAttr tokenTask(int64_t size) {
    return domain("t", b.getDictionaryAttr({s("kind", "token_tasks"), num("size", size)}));
  }
  tile::Family family(llvm::StringRef name, llvm::ArrayRef<Attribute> domain) {
    return createOp<tile::Family>(
        b, loc, {s("family_name", name), named("domain", b.getArrayAttr(domain))}, {}, {}, true);
  }
  void buffer(llvm::StringRef name, llvm::StringRef kind, llvm::ArrayRef<Attribute> dims,
              Type dtype, Attribute layout = {}, StringAttr param = {}) {
    NamedAttrList attrs({s("sym_name", name), s("kind", kind), named("dims", b.getArrayAttr(dims)),
                         named("dtype", TypeAttr::get(dtype))});
    if (layout)
      attrs.append(named("layout", layout));
    if (param)
      attrs.append(named("param", param));
    createOp<tile::Buffer>(b, loc, attrs.getAttrs());
  }
  void mmaFamily(llvm::StringRef name, llvm::ArrayRef<Attribute> domain, llvm::StringRef weight,
                 llvm::StringRef input, llvm::StringRef output, tile::RowsAttr inRows,
                 tile::RowsAttr outRows, llvm::StringRef row, DictionaryAttr kb, bool swiglu,
                 bool routed) {
    auto program = family(name, domain);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(&program.getBody().front());
    auto ctx = b.getContext();
    NamedAttrList loadAttrs({ref("buffer", weight), s("row_tile", row), named("k_range", kb)});
    if (routed)
      loadAttrs.append(s("expert", "e"));
    auto w = createOp<tile::LoadW>(b, loc, loadAttrs.getAttrs(), {},
                                   tile::WeightStreamType::get(ctx, {d.bm, d.bk}, shape.dtype));
    auto a = createOp<tile::Gather>(
        b, loc, {ref("buffer", input), named("rows", inRows), named("k_range", kb)}, {},
        tile::ActStreamType::get(ctx, {d.bk}, shape.dtype));
    auto mma = createOp<tile::Mma>(b, loc, {}, {w.getStream(), a.getStream()},
                                   tile::AccumulatorType::get(ctx, {d.bm}, b.getF32Type()));
    auto epi =
        createOp<tile::Epilogue>(b, loc, {s("kind", swiglu ? "swiglu" : "identity")}, mma.getAcc(),
                                 tile::OutputType::get(ctx, {swiglu ? d.bm / 2 : d.bm},
                                                       swiglu ? shape.dtype : b.getF32Type()));
    NamedAttrList storeAttrs({ref("buffer", output), named("rows", outRows), s("col_tile", row)});
    if (output == "partials")
      storeAttrs.append(s("split", "s"));
    createOp<tile::Store>(b, loc, storeAttrs.getAttrs(), epi.getOutput());
  }

  func::FuncOp func;
  graph::MoeLayer graphLayer;
  OpBuilder b;
  Location loc;
  LayerShape shape;
  const Derived &d;
  const Policy &policy;
};

class GraphToTile : public impl::GraphToTileBase<GraphToTile> {
public:
  void runOnOperation() override {
    if (auto error = lower()) {
      getOperation().emitError() << "jq-graph-to-tile: " << llvm::toString(std::move(error));
      signalPassFailure();
    }
  }

private:
  llvm::Error lower() {
    auto module = getOperation();
    auto target = TargetSpec::read(module->getAttrOfType<DictionaryAttr>("jq.target"), "jq.target");
    if (!target)
      return target.takeError();
    auto device = DeviceInfo::read(module->getAttrOfType<DictionaryAttr>("jq.device"), "jq.device");
    if (!device)
      return device.takeError();
    auto policy = Policy::read(module->getAttrOfType<DictionaryAttr>("jq.policy"), "jq.policy");
    if (!policy)
      return policy.takeError();
    auto buckets = module->getAttrOfType<DenseI64ArrayAttr>("jq.buckets");
    if (!buckets || buckets.empty() || buckets[0] < 1 ||
        std::adjacent_find(buckets.asArrayRef().begin(), buckets.asArrayRef().end(),
                           std::greater_equal<>()) != buckets.asArrayRef().end())
      return llvm::createStringError("jq.buckets must be positive and strictly increasing");
    for (auto func : llvm::make_early_inc_range(module.getOps<func::FuncOp>())) {
      auto layers = func.getOps<graph::MoeLayer>();
      if (!llvm::hasSingleElement(layers))
        return llvm::createStringError("expected one jq_graph.moe_layer in @%s",
                                       func.getSymName().str().c_str());
      auto layer = *layers.begin();
      auto x = llvm::cast<RankedTensorType>(layer.getX().getType());
      auto w13 = llvm::cast<graph::WeightType>(layer.getW13().getType()).getShape();
      std::optional<int64_t> shared;
      if (layer.getWs13())
        shared = llvm::cast<graph::WeightType>(layer.getWs13().getType()).getShape()[0] / 2;
      LayerShape shape{
          x.getDimSize(1),    w13[1] / 2,          w13[0], layer.getRouting().getTopK(), shared,
          x.getElementType(), buckets.asArrayRef()};
      auto d = Derived::compute(shape, *target, *device, *policy);
      if (!d)
        return d.takeError();
      if (2 * shape.intermediate % d->bm || (shared && 2 * *shared % d->bm))
        return llvm::createStringError(
            "2I, 2Is must divide into BM=%lld row tiles, got I=%lld, Is=%lld", (long long)d->bm,
            (long long)shape.intermediate, (long long)shared.value_or(0));
      if (failed(TileBuilder(func, layer, shape, *d, *policy).lower()))
        return llvm::createStringError("unable to lower the layer bindings");
    }
    return llvm::Error::success();
  }
};
} // namespace
} // namespace jq
