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
    auto rows = integer(tile, "rows"), cols = integer(tile, "cols");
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
        int64_t notifications = 1;
        bool all = false, peer = v.getPlace() == Place::peer;
        for (auto [writer, w] : writers[v.getBuffer()]) {
          if (v.getStart() >= w.getStart() + w.getWidth() ||
              w.getStart() >= v.getStart() + v.getWidth())
            continue;
          sources.push_back(writer.getId());
          peer |= w.getPlace() == Place::peer;
          auto whole = [](Domain d) { return d == Domain::tokens || d == Domain::experts; };
          all |= whole(a.getDomain()) || whole(writer.getDomain());
          // A writer of whole rows publishes a block once, whichever page the reader asks for.
          if (w.getAxis() == Axis::all && writer.getDomain() == Domain::blocks)
            unit = m.lookupSymbol<Buffer>(w.getBuffer().getValue()).getColumns();
          if (w.getAxis() == Axis::out && w.getPlace() != Place::acc) {
            unit = cols / split(writer);
            notifications = integer(tile, "groups");
          }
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
        auto scope = peer                          ? "flag"
                     : v.getPlace() == Place::smem ? "mbarrier"
                     : v.getPlace() == Place::acc  ? "register"
                                                   : "counter";
        NamedAttrList info;
        info.set("writers", b.getArrayAttr(sources));
        info.set("scope", b.getStringAttr(scope));
        info.set("from", b.getStringAttr(peer ? "all_ranks" : "self"));
        info.set("ranks", peer ? m->getAttr("jq.ranks") : b.getI64IntegerAttr(1));
        info.set("rows", b.getI64IntegerAttr(rows));
        info.set("cols", b.getI64IntegerAttr(unit));
        auto count = llvm::divideCeil(v.getWidth(), unit) * sources.size() * notifications;
        info.set("count", all ? Attribute(b.getStringAttr("all_tiles"))
                              : Attribute(b.getI64IntegerAttr(count)));
        reads.push_back(change(v, v.getPlace(), v.getRows(), v.getAxis(), v.getLink(),
                               info.getDictionary(&getContext())));
      }
      a.setReadsAttr(b.getArrayAttr(reads));
    }
  }
};
} // namespace
} // namespace jq
