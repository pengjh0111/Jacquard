#include "jq/Dialect/Tile/Tile.h"
#include "jq/Support/TargetSpec.h"
#include "jq/Transforms/Passes.h"
using namespace mlir;
using namespace heddle::tileview;
namespace jq {
#define GEN_PASS_DEF_TILEDECOMPOSE
#include "jq/Transforms/Passes.h.inc"
namespace {
class TileDecompose : public impl::TileDecomposeBase<TileDecompose> {
public:
  using impl::TileDecomposeBase<TileDecompose>::TileDecomposeBase;
  void runOnOperation() override {
    auto m = getOperation();
    TargetSpec gpu(m);
    if (!gpu.gpu) {
      m.emitError("jq-tile-decompose: missing GPU");
      return signalPassFailure();
    }
    auto [shape, path] = StringRef(tile.getValue()).split(':');
    int64_t wantRows = 0, wantCols = 0;
    auto [r, c] = shape.split('x');
    if ((!shape.empty() && (r.getAsInteger(10, wantRows) || c.getAsInteger(10, wantCols) ||
                            wantRows <= 0 || wantCols <= 0)) ||
        (!path.empty() && path != "direct" && path != "hbm")) {
      m.emitError("jq-tile-decompose: invalid tile ") << tile;
      return signalPassFailure();
    }
    auto t = gpu.tile(), n = t.getAs<DictionaryAttr>("n");
    auto bytes = integer(t, "k_bytes");
    int64_t stages = 4, groups = 2;
    Action pull;
    for (auto a : m.getOps<Action>())
      if (a.getKind() == Kind::copy && view(a.getReads()).getPlace() == Place::peer)
        pull = a;
    if (path == "direct" && !pull) {
      m.emitError("jq-tile-decompose: direct requires peer copy");
      return signalPassFailure();
    }
    for (auto row : t.getAs<ArrayAttr>("m")) {
      auto rows = cast<IntegerAttr>(row).getInt();
      if (wantRows && rows != wantRows)
        continue;
      // Prefer a full output page. A group issues one MMA per slice.
      for (auto cols = page; cols > 0; cols -= integer(n, "step")) {
        if ((wantCols && wantCols != cols) || page % cols || cols % groups)
          continue;
        auto slice = cols / groups;
        if (slice < integer(n, "min") || slice > integer(n, "max") ||
            (slice - integer(n, "min")) % integer(n, "step"))
          continue;
        int64_t smem = 0;
        bool legal = true;
        for (auto a : m.getOps<Action>())
          if (a.getKind() == Kind::mma) {
            auto ax = view(a.getReads()), wt = view(a.getReads(), 1);
            auto x = ax.getElement().getIntOrFloatBitWidth() / 8,
                 w = wt.getElement().getIntOrFloatBitWidth() / 8;
            auto k = a->getAttrOfType<IntegerAttr>("k").getInt(),
                 out = a->getAttrOfType<IntegerAttr>("n").getInt();
            if (k % page || out % cols || page * x % bytes || page * w % bytes)
              legal = false;
            smem = std::max(smem, stages * page * (rows * x + cols * w));
          }
        if (!legal || !smem ||
            smem + stages * 2 * int64_t(sizeof(uint64_t)) > gpu.get("memory", "smem"))
          continue;
        for (bool direct : {false, true}) {
          if ((direct && !pull) || (!path.empty() && direct != (path == "direct")))
            continue;
          if (direct) {
            auto from = view(pull.getReads()), to = view(pull.getWrites());
            for (auto a : m.getOps<Action>())
              if (view(a.getReads()).getBuffer() == to.getBuffer()) {
                SmallVector<Attribute> reads(a.getReads().begin(), a.getReads().end());
                reads[0] = from;
                a.setReadsAttr(ArrayAttr::get(&getContext(), reads));
              }
            m.lookupSymbol<Buffer>(to.getBuffer().getValue()).erase();
            pull.erase();
          }
          Builder b(&getContext());
          NamedAttrList layout;
          auto add = [&](StringRef key, int64_t v) { layout.set(key, b.getI64IntegerAttr(v)); };
          add("rows", rows);
          add("cols", cols);
          add("groups", groups);
          add("stages", stages);
          add("smem", smem);
          layout.set("direct", b.getBoolAttr(direct));
          m->setAttr("jq.tile", layout.getDictionary(&getContext()));
          return;
        }
      }
    }
    m.emitError("jq-tile-decompose: no legal tile ")
        << tile << " within smem " << gpu.get("memory", "smem");
    signalPassFailure();
  }
};
} // namespace
} // namespace jq
