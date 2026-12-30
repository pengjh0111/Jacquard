#include "jq/Dialect/Tile/Tile.h"
#include "jq/Support/IR.h"
#include "jq/Transforms/Passes.h"

using namespace mlir;
using namespace heddle::tileview;
namespace jq {
#define GEN_PASS_DEF_TILEEVENTS
#include "jq/Transforms/Passes.h.inc"
namespace {
class TileEvents : public impl::TileEventsBase<TileEvents> {
  void runOnOperation() override {
    auto m = getOperation();
    auto tile = m->getAttrOfType<DictionaryAttr>("jq.tile");
    if (!tile) {
      m.emitError("jq-tile-events: missing tile");
      return signalPassFailure();
    }
    auto rows = integer(tile, "rows"), cols = integer(tile, "cols") / integer(tile, "groups");
    Builder b(&getContext());
    DenseMap<Attribute, SmallVector<std::pair<Action, ViewAttr>>> writers;
    for (auto a : m.getOps<Action>())
      for (auto v : a.getWrites().getAsRange<ViewAttr>())
        writers[v.getBuffer()].push_back({a, v});
    for (auto a : m.getOps<Action>()) {
      SmallVector<Attribute> reads;
      for (auto v : a.getReads().getAsRange<ViewAttr>()) {
        SmallVector<Attribute> sources;
        int64_t unit = v.getWidth();
        bool all = false, peer = v.getPlace() == Place::peer;
        for (auto [writer, w] : writers[v.getBuffer()]) {
          if (v.getStart() >= w.getStart() + w.getWidth() ||
              w.getStart() >= v.getStart() + v.getWidth())
            continue;
          sources.push_back(writer.getId());
          peer |= w.getPlace() == Place::peer;
          all |= v.getRows() != w.getRows();
          unit = std::min(unit, writer.getKind() == Kind::finish ? cols : w.getWidth());
        }
        if (sources.empty()) {
          auto buf = m.lookupSymbol<Buffer>(v.getBuffer().getValue());
          if (!buf || !buf.getArgument()) {
            a.emitError("jq-tile-events: no writer for ") << v.getBuffer();
            return signalPassFailure();
          }
          reads.push_back(v);
          continue;
        }
        auto scope = peer                                                        ? "peer_counter"
                     : v.getPlace() == Place::smem || v.getPlace() == Place::acc ? "mbarrier"
                                                                                 : "counter";
        NamedAttrList info;
        info.set("writers", b.getArrayAttr(sources));
        info.set("scope", b.getStringAttr(scope));
        info.set("rows", b.getI64IntegerAttr(rows));
        info.set("cols", b.getI64IntegerAttr(unit));
        info.set("count", all ? Attribute(b.getStringAttr("all_tiles"))
                              : Attribute(b.getI64IntegerAttr(llvm::divideCeil(v.getWidth(), unit) *
                                                              sources.size())));
        reads.push_back(ViewAttr::get(&getContext(), v.getBuffer(), v.getRows(), v.getStart(),
                                      v.getWidth(), v.getPlace(), v.getElement(), v.getScale(),
                                      v.getLink(), info.getDictionary(&getContext())));
      }
      a.setReadsAttr(b.getArrayAttr(reads));
    }
  }
};
} // namespace
} // namespace jq
