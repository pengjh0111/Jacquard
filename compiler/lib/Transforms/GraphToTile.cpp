#include "jq/Dialect/Graph/Graph.h"
#include "jq/Dialect/Tile/Tile.h"
#include "jq/Support/Derived.h"
#include "jq/Support/IR.h"
#include "jq/Support/Schema.h"
#include "jq/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

using namespace mlir;

namespace jq {
#define GEN_PASS_DEF_GRAPHTOTILE
#include "jq/Transforms/Passes.h.inc"

namespace {
class TileBuilder {
public:
  TileBuilder(func::FuncOp func, heddle::dynamic_graph::MoeLayer layer, const LayerShape &shape)
      : func(func), graphLayer(layer), b(func), loc(layer.getLoc()), shape(shape) {}

  LogicalResult lower() {
    auto mode = graphLayer.getRouting().getMode();
    bool internal = mode == heddle::dynamic_graph::Mode::internal;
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
    NamedAttrList dims({num(schema::H, h), num(schema::I, i), num(schema::E, e), num(schema::K, k),
                        num(schema::Bmax, shape.buckets.back())});
    if (shared)
      dims.append(num(schema::Is, is));
    auto layer = createOp<heddle::tileview::Layer>(
        b, loc,
        {s("sym_name", func.getSymName()), named("dims", dims.getDictionary(b.getContext())),
         named("dtype", TypeAttr::get(shape.dtype)),
         named("mode", heddle::dynamic_graph::ModeAttr::get(b.getContext(), mode)),
         named("buckets", b.getDenseI64ArrayAttr(shape.buckets))},
        {}, {}, true);
    b.setInsertionPointToEnd(&layer.getBody().front());
    using namespace heddle::tileview;
    auto ctx = b.getContext();
    auto tokens = SymDimAttr::get(ctx, SymDim::tokens);
    auto pairs = SymDimAttr::get(ctx, SymDim::pairs);
    Type f32 = b.getF32Type();
    buffer("x", BufferKind::input, {tokens, n(h)}, shape.dtype, Abi::x);
    buffer("out", BufferKind::output, {tokens, n(h)}, shape.dtype, Abi::out);
    buffer("topk_ids", internal ? BufferKind::output : BufferKind::input, {tokens, n(k)},
           b.getI32Type(), Abi::topk_ids);
    buffer("topk_w", internal ? BufferKind::output : BufferKind::input, {tokens, n(k)}, f32,
           Abi::topk_weights);
    for (auto [name, value] :
         {std::pair<llvm::StringRef, Value>{"w_router", graphLayer.getRouter()},
          {"w13", graphLayer.getW13()},
          {"w2", graphLayer.getW2()},
          {"ws13", graphLayer.getWs13()},
          {"ws2", graphLayer.getWs2()}}) {
      if (!value)
        continue;
      auto type = llvm::cast<heddle::dynamic_graph::WeightType>(value.getType());
      auto arg = llvm::dyn_cast<BlockArgument>(value);
      auto param =
          arg ? func.getArgAttrOfType<StringAttr>(arg.getArgNumber(), "jq.param") : StringAttr{};
      if (!type.getLayout() || !param)
        return graphLayer.emitError("jq-graph-to-tile: missing weight layout or jq.param for ")
               << name;
      llvm::SmallVector<Attribute> dimensions;
      for (auto dim : type.getShape())
        dimensions.push_back(n(dim));
      buffer(name, BufferKind::weight, dimensions, shape.dtype, {}, type.getLayout(), param);
    }
    if (internal) {
      buffer("logits", BufferKind::logits, {tokens, n(e)}, f32);
      buffer("local_ids", BufferKind::route_ids, {tokens, n(k)}, b.getI32Type());
      buffer("local_weights", BufferKind::route_weights, {tokens, n(k)}, f32);
    }
    buffer("packed_x", BufferKind::packed, {pairs, n(h)}, shape.dtype);
    auto view = [&](RowMap map, Effect effect, int64_t version, int64_t stride) {
      return ViewAttr::get(ctx, map, effect, version, 0, stride, 16);
    };
    buffer("hidden", BufferKind::h, {pairs, n(i)}, shape.dtype);
    buffer("slots", BufferKind::slots, {pairs, n(h)}, shape.dtype);
    if (shared) {
      buffer("shared_h", BufferKind::h, {tokens, n(is)}, shape.dtype);
      buffer("shared_out", BufferKind::shared_out, {tokens, n(h)}, shape.dtype);
    }
    auto contract = [&](StringRef name, StringRef w, StringRef a, StringRef dst, int64_t rows,
                        int64_t depth, Finish finish, bool routed, ActsIndex index) {
      bool down = finish == Finish::weighted_slot || finish == Finish::shared_slot;
      auto read = routed ? (down ? RowMap::grouped : RowMap::gather) : RowMap::dense;
      auto write = routed ? (down ? RowMap::scatter : RowMap::grouped) : RowMap::dense;
      NamedAttrList attrs(
          {s("sym_name", name), ref("weights", w), ref("acts", a), ref("dest", dst),
           num("rows", rows), num("depth", depth),
           named("input_view", view(read, Effect::read, down, depth)),
           named("weight_view", view(RowMap::weights, Effect::read, 0, depth)),
           named("output_view",
                 view(write, Effect::exclusive, 1, finish == Finish::swiglu ? rows / 2 : rows)),
           named("experts", ExpertsAttr::get(ctx, routed ? Experts::routed : Experts::none)),
           named("tokens", TokensAttr::get(ctx, routed ? Tokens::routed : Tokens::all)),
           named("acts_index", ActsIndexAttr::get(ctx, index)),
           named("epilogue", FinishAttr::get(ctx, finish))});
      if (routed)
        attrs.append(ref("records", "plan"));
      createOp<Contract>(b, loc, attrs.getAttrs());
    };
    if (internal) {
      contract("router", "w_router", "x", "logits", e, h, Finish::logits, false, ActsIndex::token);
      auto r = graphLayer.getRouting();
      createOp<heddle::tileview::Select>(
          b, loc,
          {s("sym_name", "selection"), ref("logits", "logits"), ref("ids", "topk_ids"),
           ref("weights", "topk_w"), num("k", k),
           named("score", heddle::dynamic_graph::ScoreAttr::get(ctx, *r.getScore())),
           named("renorm", b.getBoolAttr(*r.getRenorm())),
           named("logits_dtype", TypeAttr::get(r.getLogits()))});
    }
    if (shared) {
      contract("shared_up", "ws13", "x", "shared_h", 2 * is, h, Finish::swiglu, false,
               ActsIndex::token);
      contract("shared_down", "ws2", "shared_h", "shared_out", h, is, Finish::shared_slot, false,
               ActsIndex::token);
    }
    createOp<Plan>(b, loc,
                   {s("sym_name", "plan"), ref("ids", "topk_ids"), ref("weights", "topk_w"),
                    num("record_stride",
                        shape.buckets.back() * graphLayer.getRouting().maxOccurrencesPerToken()),
                    ref("packed", "packed_x"),
                    named("packed_view", view(RowMap::grouped, Effect::exclusive, 1, h)),
                    named("lines", b.getArrayAttr({FlatSymbolRefAttr::get(ctx, "up"),
                                                   FlatSymbolRefAttr::get(ctx, "down")}))});
    contract("up", "w13", "x", "hidden", 2 * i, h, Finish::swiglu, true, ActsIndex::token);
    contract("down", "w2", "hidden", "slots", h, i, Finish::weighted_slot, true, ActsIndex::pair);
    NamedAttrList args({s("sym_name", "merge"), ref("slots", "slots"), ref("ids", "topk_ids"),
                        ref("out", "out"), num("k", k), ref("records", "plan"),
                        named("reduction", view(RowMap::reduce_slots, Effect::ordered, 1, h))});
    if (shared)
      args.append(ref("shared_out", "shared_out"));
    createOp<Combine>(b, loc, args.getAttrs());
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
  void buffer(llvm::StringRef name, heddle::tileview::BufferKind kind,
              llvm::ArrayRef<Attribute> dims, Type dtype,
              std::optional<heddle::tileview::Abi> abi = {}, Attribute layout = {},
              StringAttr param = {}) {
    NamedAttrList attrs({s("sym_name", name),
                         named("kind", heddle::tileview::BufferKindAttr::get(b.getContext(), kind)),
                         named("dims", b.getArrayAttr(dims)),
                         named("dtype", TypeAttr::get(dtype))});
    if (abi)
      attrs.append("abi", heddle::tileview::AbiAttr::get(b.getContext(), *abi));
    if (layout)
      attrs.append(named("layout", layout));
    if (param)
      attrs.append(named("param", param));
    createOp<heddle::tileview::Buffer>(b, loc, attrs.getAttrs());
  }
  func::FuncOp func;
  heddle::dynamic_graph::MoeLayer graphLayer;
  OpBuilder b;
  Location loc;
  LayerShape shape;
};

class GraphToTile : public impl::GraphToTileBase<GraphToTile> {
public:
  using Base::Base;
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
    auto buckets = module->getAttrOfType<DenseI64ArrayAttr>("jq.buckets");
    if (!buckets || buckets.empty() || buckets[0] < 1 ||
        std::adjacent_find(buckets.asArrayRef().begin(), buckets.asArrayRef().end(),
                           std::greater_equal<>()) != buckets.asArrayRef().end())
      return llvm::createStringError("jq.buckets must be positive and strictly increasing");
    for (auto func : llvm::make_early_inc_range(module.getOps<func::FuncOp>())) {
      auto layers = func.getOps<heddle::dynamic_graph::MoeLayer>();
      if (!llvm::hasSingleElement(layers))
        return llvm::createStringError("expected one dynamic_graph.moe_layer in @%s",
                                       func.getSymName().str().c_str());
      auto layer = *layers.begin();
      auto x = llvm::cast<RankedTensorType>(layer.getX().getType());
      auto w13 = llvm::cast<heddle::dynamic_graph::WeightType>(layer.getW13().getType()).getShape();
      std::optional<int64_t> shared;
      if (layer.getWs13())
        shared =
            llvm::cast<heddle::dynamic_graph::WeightType>(layer.getWs13().getType()).getShape()[0] /
            2;
      LayerShape shape{
          x.getDimSize(1),    w13[1] / 2,          w13[0], layer.getRouting().getTopK(), shared,
          x.getElementType(), buckets.asArrayRef()};
      if (auto error = shape.validate())
        return error;
      if (failed(TileBuilder(func, layer, shape).lower()))
        return llvm::createStringError("unable to lower the layer bindings");
    }
    return llvm::Error::success();
  }
};
} // namespace
} // namespace jq
