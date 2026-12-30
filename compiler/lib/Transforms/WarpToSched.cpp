#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/TargetSpec.h"
#include "jq/Transforms/Passes.h"

using namespace mlir;
using namespace heddle::tileview;
using namespace heddle::warp;
namespace jq {
#define GEN_PASS_DEF_WARPTOSCHED
#include "jq/Transforms/Passes.h.inc"
namespace {
class WarpToSched : public impl::WarpToSchedBase<WarpToSched> {
  void runOnOperation() override {
    auto m = getOperation();
    auto schedules = m.getOps<Schedule>();
    if (!llvm::hasSingleElement(schedules) || !(*schedules.begin())->hasAttr("verified")) {
      m.emitError("jq-warp-to-sched: jq-check-schedule must pass first");
      return signalPassFailure();
    }
    auto s = *schedules.begin();
    OpBuilder b(s);
    NamedAttrList layout;
    auto set = [&](StringRef key, int64_t val) { layout.set(key, b.getI64IntegerAttr(val)); };
    auto tile = m->getAttrOfType<DictionaryAttr>("jq.tile");
    auto experts = m->getAttrOfType<ArrayAttr>("jq.placement").size();
    auto ranks = m->getAttrOfType<IntegerAttr>("jq.ranks").getInt();
    auto top = m->getAttrOfType<IntegerAttr>("jq.top_k").getInt();
    auto tokens = m->getAttrOfType<IntegerAttr>("jq.max_tokens").getInt();
    auto pairs = tokens * top * ranks;
    auto blocks = llvm::divideCeil(pairs, integer(tile, "rows"));
    set("blocks", blocks);
    set("experts", experts);
    set("top_k", top);
    set("windows", ranks);
    set("sms", m->getAttrOfType<IntegerAttr>("jq.sms").getInt());
    set("threads", s.getThreads());
    set("launch_regs", s.getLaunchRegs());
    layout.set("smem", s->getAttr("smem"));
    layout.set("tmem", s->getAttr("tmem"));
    set("ring_bytes", integer(tile, "smem"));
    set("barrier_base", 1);
    int64_t offset = 0;
    auto allocate = [&](int64_t size) {
      int64_t start = offset;
      offset += llvm::alignTo(size, 128);
      return start;
    };
    set("phase_counters", allocate(2 * sizeof(uint32_t)));
    for (auto a : m.getOps<Action>()) {
      if (a.getKind() == Kind::count)
        set("counts", allocate(experts * sizeof(uint32_t)));
      if (a.getKind() == Kind::finish && !a.getScalar().empty()) {
        auto buf = m.lookupSymbol<Buffer>(view(a.getWrites()).getBuffer().getValue());
        auto size = experts * blocks * llvm::divideCeil(buf.getColumns(), page);
        a->setAttr("counter", b.getI64IntegerAttr(allocate(size * sizeof(uint32_t))));
      }
    }
    set("clear_bytes", offset);
    set("table", allocate(experts * pairs * sizeof(uint32_t)));
    for (auto a : m.getOps<Action>()) {
      if (a.getKind() == Kind::combine || a.getKind() == Kind::count)
        continue;
      auto out = view(a.getWrites());
      if (out.getPlace() != Place::self && out.getPlace() != Place::peer)
        continue;
      auto buf = m.lookupSymbol<Buffer>(out.getBuffer().getValue());
      auto rows = out.getRows() == Rows::token ? tokens : pairs;
      int64_t bytes = rows * buf.getColumns() * out.getElement().getIntOrFloatBitWidth() / 8;
      if (!out.getScale().empty())
        bytes += 4 * llvm::divideCeil(rows, out.getScale()[0]) *
                 llvm::divideCeil(buf.getColumns(), out.getScale()[1]);
      buf->setAttr("offset", b.getI64IntegerAttr(allocate(bytes)));
      buf->setAttr("window", b.getBoolAttr(out.getPlace() == Place::peer || ranks > 1));
    }
    set("workspace", offset);
    auto plan = heddle::execplan::Plan::create(b, s.getLoc(), layout.getDictionary(&getContext()));
    auto &body = plan.getBody().emplaceBlock();
    s->moveBefore(&body, body.end());
  }
};
} // namespace
} // namespace jq
