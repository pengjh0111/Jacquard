#include "jq/Dialect/Tile/Tile.h"
#include "jq/Support/IR.h"
#include "jq/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/IRMapping.h"

using namespace mlir;
using namespace heddle::tileview;
namespace dg = heddle::dynamic_graph;
namespace jq {
#define GEN_PASS_DEF_GRAPHTOTILE
#include "jq/Transforms/Passes.h.inc"

namespace {
class Expansion {
  ModuleOp module;
  func::FuncOp fn;
  OpBuilder b;
  MLIRContext *ctx;
  Location loc;
  DenseMap<Value, ViewAttr> views;

  ViewAttr table, counts, origin;
  int stage = 0;
  ViewAttr buffer(StringRef name, Rows rows, int64_t cols, Type type, ArrayRef<int64_t> scale = {},
                  Place place = Place::self, IntegerAttr arg = {}) {
    auto buf = Buffer::create(b, loc, name, cols, arg);
    buf->setAttr("bits", b.getI64IntegerAttr(type.getIntOrFloatBitWidth()));
    buf->setAttr("storage", b.getStringAttr(stringifyRows(rows)));
    buf->setAttr("scale", b.getDenseI64ArrayAttr(scale));
    auto bytes = cols * type.getIntOrFloatBitWidth() / 8;
    if (rows != Rows::range && !scale.empty())
      bytes += 4 * llvm::divideCeil(cols, scale[1]);
    buf->setAttr("stride", b.getI64IntegerAttr(llvm::alignTo(bytes, 16)));
    if (arg) {
      auto names = fn->getAttrOfType<ArrayAttr>("jq.names");
      buf->setAttr("key", names && arg.getInt() < int64_t(names.size()) ? names[arg.getInt()]
                                                                        : b.getStringAttr(name));
    }
    return ViewAttr::get(ctx, FlatSymbolRefAttr::get(ctx, name), rows, rows, Axis::all, 0,
                         std::min(cols, page), place, type, b.getDenseI64ArrayAttr(scale), {}, {});
  }
  ViewAttr rows(StringRef name, Value v, Place place = Place::self, IntegerAttr arg = {}) {
    auto t = cast<dg::RowsType>(v.getType());
    return views[v] =
               buffer(name, t.getDomain() == dg::RowDomain::token ? Rows::token : Rows::routed,
                      t.getShape()[0], t.getElementType(), t.getScale(), place, arg);
  }
  ViewAttr access(ViewAttr v, Axis axis) { return change(v, v.getPlace(), v.getRows(), axis); }
  Buffer get(ViewAttr v) { return module.lookupSymbol<Buffer>(v.getBuffer().getValue()); }
  Action action(Kind kind, StringRef name, ArrayRef<Attribute> reads, ArrayRef<Attribute> writes,
                int id = 0, bool experts = false) {
    auto ref = FlatSymbolRefAttr::get(ctx, name);
    SymbolRefAttr symbol =
        id ? SymbolRefAttr::get(ctx, "fc" + std::to_string(id), {ref}) : SymbolRefAttr(ref);
    return Action::create(b, loc, symbol, kind, b.getArrayAttr(reads), b.getArrayAttr(writes),
                          id                   ? Domain::tiles
                          : experts            ? Domain::experts
                          : kind == Kind::copy ? Domain::blocks
                                               : Domain::tokens,
                          symbol.getRootReference().getValue());
  }
  LogicalResult contract(dg::Contract op) {
    auto x = views.lookup(op.getInput()), w = views.lookup(op.getWeight());
    if (!x || !w)
      return op.emitError("contract needs an available page and weight");
    auto wt = op.getWeight().getType();
    bool routed = wt.getDomain() == dg::WeightDomain::expert;
    auto result = op.getOut();
    dg::Map map;
    if (!result.hasOneUse())
      return op.emitError("contract needs one consumer");
    if ((map = dyn_cast<dg::Map>(*result.getUsers().begin()))) {
      result = map.getOut();
      if (!result.hasOneUse())
        return map.emitError("map needs one consumer");
    }
    if (auto enc = dyn_cast<dg::Encode>(*result.getUsers().begin()))
      result = enc.getOut();
    if (!result.hasOneUse())
      return op.emitError("expected one encoded consumer");
    bool returns = isa<dg::Reduce>(*result.getUsers().begin());
    if (map && map.getSplit() == 2)
      get(w)->setAttr("pack", b.getI64IntegerAttr(8));
    x = access(x, Axis::k);
    w = access(w, Axis::k);
    ++stage;
    auto prefix = "fc" + std::to_string(stage) + "_";
    auto k = wt.getShape()[1], n = wt.getShape()[0];
    auto sx = buffer(prefix + "x", x.getRows(), k, x.getElement(), x.getScale().asArrayRef(),
                     Place::smem);
    auto sw = buffer(prefix + "w", Rows::range, k, w.getElement(), w.getScale().asArrayRef(),
                     Place::smem);
    if (auto pack = get(w)->getAttr("pack"))
      get(sw)->setAttr("pack", pack);
    auto acc = buffer(prefix + "acc", x.getRows(), n, b.getF32Type(), {}, Place::acc);
    sx = access(sx, Axis::k);
    sw = access(sw, Axis::k);
    acc = access(acc, Axis::out);
    SmallVector<Attribute> input{x};
    if (routed) {
      if (!table)
        return op.emitError("missing exchange before expert contract");
      input.push_back(table);
      input.push_back(counts);
    }
    action(Kind::copy, "load_x", input, {sx}, stage);
    action(Kind::copy, "load_w", {w}, {sw}, stage);
    auto mma = action(Kind::mma, "mma", {sx, sw}, {acc}, stage);
    mma->setAttr("k", b.getI64IntegerAttr(k));
    mma->setAttr("n", b.getI64IntegerAttr(n));
    auto dst = access(rows(prefix + "out", result), Axis::out);
    if (returns)
      get(dst)->setAttr("returning", b.getUnitAttr());
    SmallVector<Attribute> read{acc};
    if (routed && returns)
      read.push_back(origin);
    // A weight scale that spans the row belongs to one output channel and is applied once.
    if (!w.getScale().empty() && w.getScale()[1] > page)
      read.push_back(access(w, Axis::out));
    auto finish = action(Kind::finish, "finish", read, {dst}, stage);
    if (map) {
      finish->setAttr("split", map.getSplitAttr());
      IRMapping mapping;
      map.getBody().cloneInto(&finish.getScalar(), mapping);
    }
    return success();
  }

public:
  Expansion(ModuleOp m, func::FuncOp f)
      : module(m), fn(f), b(f), ctx(m.getContext()), loc(f.getLoc()) {}
  LogicalResult run() {
    auto placement = fn->getAttrOfType<ArrayAttr>("jq.placement");
    auto ranks = module->getAttrOfType<IntegerAttr>("jq.ranks");
    auto limit = fn->getAttrOfType<IntegerAttr>("jq.max_tokens");
    if (!module->hasAttr("jq.gpu") || !ranks || ranks != fn->getAttr("jq.ranks") || !placement ||
        placement.empty() || !limit || limit.getInt() < 1)
      return fn.emitError("jq-graph-to-tile: invalid ranks, placement, max_tokens or missing GPU");
    for (auto entry : placement) {
      auto hosts = dyn_cast<ArrayAttr>(entry);
      if (!hosts || hosts.empty())
        return fn.emitError("invalid placement ") << entry;
      if (hosts.size() != 1)
        return fn.emitError("expert replicas require dynamic scheduling");
      for (auto h : hosts) {
        auto r = dyn_cast<IntegerAttr>(h);
        if (!r || r.getInt() < 0 || r.getInt() >= ranks.getInt())
          return fn.emitError("invalid rank ") << h;
      }
    }
    module->setAttr("jq.placement", placement);
    module->setAttr("jq.max_tokens", limit);
    if (!fn.getBody().hasOneBlock())
      return fn.emitError("expected one layer block");
    for (auto arg : fn.getArguments()) {
      auto id = b.getI64IntegerAttr(arg.getArgNumber());
      auto name = "arg" + std::to_string(arg.getArgNumber());
      if (auto w = dyn_cast<dg::WeightType>(arg.getType())) {
        views[arg] = buffer(name, Rows::range, w.getShape()[1], w.getElementType(), w.getScale(),
                            Place::self, id);
        auto buf = get(views[arg]);
        buf->setAttr("height", b.getI64IntegerAttr(w.getShape()[0]));
        buf->setAttr("expert", b.getBoolAttr(w.getDomain() == dg::WeightDomain::expert));
      } else if (isa<dg::RowsType>(arg.getType()))
        rows(name, arg, Place::self, id);
      else if (auto t = dyn_cast<RankedTensorType>(arg.getType()); t && t.getRank() == 2)
        views[arg] =
            buffer(name, Rows::token, t.getDimSize(1), t.getElementType(), {}, Place::self, id);
      else
        return fn.emitError("unsupported argument ") << arg.getType();
    }
    for (auto &op : fn.front()) {
      if (auto enc = dyn_cast<dg::Encode>(op)) {
        if (views.contains(enc.getOut()))
          continue;
        if (!views.contains(enc.getInput()))
          return enc.emitError("unsupported encode source");
        action(Kind::encode, "encode", {views[enc.getInput()]}, {rows("encoded", enc.getOut())});
      } else if (auto ex = dyn_cast<dg::Exchange>(op)) {
        auto source = views.lookup(ex.getInput());
        if (!source || !views.contains(ex.getIds()))
          return ex.emitError("missing exchange inputs");
        module->setAttr("jq.top_k", b.getI64IntegerAttr(ex.getIds().getType().getDimSize(1)));
        table = buffer("rows", Rows::routed, 1, b.getI32Type());
        counts = buffer("counts", Rows::range, 1, b.getI32Type());
        get(table)->setAttr("table", b.getUnitAttr());
        get(counts)->setAttr("counts", b.getUnitAttr());
        // Rows are counted per expert on this rank. The totals leave once every block has counted.
        auto tally = buffer("tally", Rows::range, 1, b.getI32Type());
        origin = buffer("origin", Rows::routed, 1, b.getI32Type());
        get(tally)->setAttr("tally", b.getUnitAttr());
        get(origin)->setAttr("origin", b.getUnitAttr());
        get(origin)->setAttr("stride", b.getI64IntegerAttr(4));
        action(Kind::count, "count", {views[ex.getIds()]}, {table, tally});
        action(Kind::copy, "publish", {tally}, {counts}, 0, true);
        action(Kind::copy, "pull", {source, table, counts}, {rows("routed", ex.getOut()), origin});
      } else if (auto c = dyn_cast<dg::Contract>(op)) {
        if (failed(contract(c)))
          return failure();
      } else if (auto map = dyn_cast<dg::Map>(op)) {
        if (!map.getInput().getDefiningOp<dg::Contract>())
          return map.emitError("expected contract before map");
      } else if (auto red = dyn_cast<dg::Reduce>(op)) {
        auto slot = views.lookup(red.getInput());
        if (!slot || !views.contains(red.getWeights()) || !views.contains(red.getIds()) ||
            (red.getShared() && !views.contains(red.getShared())))
          return red.emitError("unbound reduce operands");
        SmallVector<Attribute> reads{change(slot, Place::self, Rows::token, Axis::all),
                                     views[red.getWeights()], views[red.getIds()]};
        if (red.getShared())
          reads.push_back(views[red.getShared()]);
        auto output = rows("output", red.getOut());
        get(output)->setAttr("result", b.getUnitAttr());
        action(Kind::combine, "combine", reads, {output});
      } else if (auto ret = dyn_cast<func::ReturnOp>(op)) {
        if (ret.getNumOperands() != 1 || !ret.getOperand(0).getDefiningOp<dg::Reduce>())
          return ret.emitError("expected reduced output");
      } else
        return op.emitError("jq-graph-to-tile: unsupported operation");
    }
    fn.erase();
    return success();
  }
};
class GraphToTile : public impl::GraphToTileBase<GraphToTile> {
  void runOnOperation() override {
    auto fns = getOperation().getOps<func::FuncOp>();
    if (!llvm::hasSingleElement(fns)) {
      getOperation().emitError("jq-graph-to-tile: expected one function");
      return signalPassFailure();
    }
    if (failed(Expansion(getOperation(), *fns.begin()).run()))
      signalPassFailure();
  }
};
} // namespace
} // namespace jq
