#include "jq/Support/OpRegistry.h"
#include "jq/Transforms/Passes.h"

using namespace mlir;
using namespace heddle::tileview;
namespace jq {
#define GEN_PASS_DEF_TILEDECOMPOSE
#include "jq/Transforms/Passes.h.inc"
namespace {
void replace(Action a, bool input, unsigned index, ViewAttr v) {
  auto arr = input ? a.getReads() : a.getWrites();
  SmallVector<Attribute> attrs(arr.begin(), arr.end());
  attrs[index] = v;
  auto result = ArrayAttr::get(a.getContext(), attrs);
  if (input)
    a.setReadsAttr(result);
  else
    a.setWritesAttr(result);
}
class TileDecompose : public impl::TileDecomposeBase<TileDecompose> {
public:
  using impl::TileDecomposeBase<TileDecompose>::TileDecomposeBase;
  void runOnOperation() override {
    auto m = getOperation();
    TargetSpec gpu(m);
    auto [shape, path] = StringRef(tile.getValue()).split(':');
    auto [r, c] = shape.split('x');
    int64_t wr = 0, wc = 0;
    if (!gpu.gpu ||
        (!shape.empty() &&
         (r.getAsInteger(10, wr) || c.getAsInteger(10, wc) || wr <= 0 || wc <= 0)) ||
        (!path.empty() && path != "direct" && path != "hbm")) {
      m.emitError("jq-tile-decompose: missing GPU or invalid tile ") << tile;
      return signalPassFailure();
    }
    auto list = registry(m, ops.getValue());
    if (failed(list))
      return signalPassFailure();
    auto ranks = m->getAttrOfType<IntegerAttr>("jq.ranks").getInt();
    auto link = m->getAttrOfType<DictionaryAttr>("jq.link");
    Builder b(&getContext());
    Action pull;
    auto peer = [&](ViewAttr v) {
      return change(v, Place::peer, v.getRows(), v.getAxis(), link.getAs<StringAttr>("name"));
    };
    for (auto a : m.getOps<Action>()) {
      if (a.getDomain() == Domain::blocks) {
        pull = a;
        if (ranks > 1)
          replace(a, true, 0, peer(view(a.getReads())));
      }
      if (ranks > 1)
        for (auto [i, v] : llvm::enumerate(a.getWrites().getAsRange<ViewAttr>())) {
          auto buf = m.lookupSymbol<Buffer>(v.getBuffer().getValue());
          if (buf->hasAttr("table") || buf->hasAttr("counts") ||
              (buf->hasAttr("returning") && v.getRows() == Rows::routed))
            replace(a, false, i, peer(v));
        }
    }
    if (!pull) {
      m.emitError("jq-tile-decompose: missing exchange");
      return signalPassFailure();
    }
    auto from = view(pull.getReads()), to = view(pull.getWrites());
    auto directView = change(from, from.getPlace(), to.getRows(), Axis::k, from.getLink());
    auto t = gpu.tile(), n = t.getAs<DictionaryAttr>("n");
    int64_t groups = 2;
    DictionaryAttr best;
    bool complete = false;
    for (auto base : t.getAs<ArrayAttr>("m").getAsRange<IntegerAttr>()) {
      for (bool byRows : {false, true}) {
        if (byRows && gpu.tmem())
          continue;
        int64_t rows = base.getInt() * (byRows ? groups : 1);
        if (wr && wr != rows)
          continue;
        for (auto slice = integer(n, "max"); slice >= integer(n, "min");
             slice -= integer(n, "step")) {
          auto cols = slice * (byRows ? 1 : groups);
          if ((wc && wc != cols) || (cols % page && page % cols))
            continue;
          int64_t bytes = 0;
          bool legal = true;
          for (auto a : m.getOps<Action>())
            if (a.getKind() == Kind::mma) {
              auto x = view(a.getReads()), w = view(a.getReads(), 1);
              auto k = a->getAttrOfType<IntegerAttr>("k").getInt(),
                   out = a->getAttrOfType<IntegerAttr>("n").getInt();
              auto xb = x.getElement().getIntOrFloatBitWidth() / 8,
                   wb = w.getElement().getIntOrFloatBitWidth() / 8;
              if (k % page || out % cols || page * xb % integer(t, "k_bytes") ||
                  page * wb % integer(t, "k_bytes"))
                legal = false;
              auto size = page * (rows * xb + cols * wb);
              if (!x.getScale().empty())
                size += rows * 4;
              if (!w.getScale().empty())
                size += cols * 4;
              // Eight 128-byte rows form one swizzle pattern. TMA and WGMMA agree on it only when
              // every stage starts on a pattern boundary.
              bytes = std::max(bytes, int64_t(llvm::alignTo(size, 1024)));
            }
          if (!legal || !bytes)
            continue;
          for (bool direct : {ranks == 1, ranks != 1}) {
            if (!path.empty() && direct != (path == "direct"))
              continue;
            NamedAttrList fields;
            auto add = [&](StringRef k, int64_t v) { fields.set(k, b.getI64IntegerAttr(v)); };
            add("rows", rows);
            add("cols", cols);
            add("groups", groups);
            add("slice", slice);
            fields.set("partition", b.getStringAttr(byRows ? "rows" : "columns"));
            fields.set("direct", b.getBoolAttr(direct));
            auto candidate = fields.getDictionary(&getContext());
            int64_t scratch = 0, transit = 0, barriers = 0;
            bool found = true;
            for (auto a : m.getOps<Action>()) {
              if (direct && a == pull)
                continue;
              auto x = view(a.getReads());
              if (direct && x.getBuffer() == to.getBuffer())
                x = directView;
              if (auto d = selectLeaf(m, *list, candidate, a, x)) {
                scratch = std::max(scratch, integer(d, "scratch"));
                // Rows in transit and results in the epilogue are staged at the same time.
                if (auto slots = integer(d, "slots")) {
                  auto buf = m.lookupSymbol<Buffer>(x.getBuffer().getValue());
                  auto stride = buf->getAttrOfType<IntegerAttr>("stride").getInt();
                  transit = std::max<int64_t>(transit, 128 + slots * llvm::alignTo(stride, 128));
                }
                barriers = std::max(barriers, integer(d, "barriers"));
              } else
                found = false;
            }
            auto stages = std::min<int64_t>(4, (gpu.get("memory", "smem") - scratch - transit) /
                                                   (bytes + 16));
            if (stages < 2)
              continue;
            add("stages", stages);
            add("smem", bytes * stages);
            add("scratch", scratch);
            add("transit", transit);
            add("slots",
                transit
                    ? integer(selectLeaf(m, *list, candidate, pull, view(pull.getReads())), "slots")
                    : 0);
            add("barriers", barriers);
            if (!best || found)
              best = fields.getDictionary(&getContext());
            if (found) {
              complete = true;
              break;
            }
          }
          if (complete)
            break;
        }
        if (complete)
          break;
      }
      if (complete)
        break;
    }
    if (!best) {
      m.emitError("jq-tile-decompose: no legal tile ") << tile;
      return signalPassFailure();
    }
    if (best.getAs<BoolAttr>("direct").getValue()) {
      for (auto a : m.getOps<Action>())
        if (view(a.getReads()).getBuffer() == to.getBuffer())
          replace(a, true, 0, directView);
      // Without a local copy the row table itself names the origin of a row.
      auto table = view(pull.getReads(), 1), origin = view(pull.getWrites(), 1);
      for (auto a : m.getOps<Action>())
        for (auto [i, v] : llvm::enumerate(a.getReads().getAsRange<ViewAttr>()))
          if (v.getBuffer() == origin.getBuffer())
            replace(a, true, i, table);
      m.lookupSymbol<Buffer>(to.getBuffer().getValue()).erase();
      m.lookupSymbol<Buffer>(origin.getBuffer().getValue()).erase();
      pull.erase();
    }
    m->setAttr("jq.tile", best);
    if (failed(bindLeaves(m, ops.getValue())))
      signalPassFailure();
  }
};
} // namespace
} // namespace jq
