#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/TargetSpec.h"
#include "jq/Transforms/Passes.h"
#include "mlir/Parser/Parser.h"

using namespace mlir;
using namespace heddle::warp;
using namespace heddle::tileview;
namespace jq {
#define GEN_PASS_DEF_TILETOWARP
#include "jq/Transforms/Passes.h.inc"
namespace {
class TileToWarp : public impl::TileToWarpBase<TileToWarp> {
public:
  using impl::TileToWarpBase<TileToWarp>::TileToWarpBase;
  void runOnOperation() override {
    auto m = getOperation();
    TargetSpec gpu(m);
    if (!gpu.gpu || !m->hasAttr("jq.tile") || !m.getOps<Schedule>().empty()) {
      m.emitError("jq-tile-to-warp: expected unscheduled tiles and GPU");
      return signalPassFailure();
    }
    OpBuilder b = OpBuilder::atBlockEnd(m.getBody());
    auto loc = m.getLoc();
    if (!schedule.getValue().empty()) {
      auto file = parseSourceFile<ModuleOp>(schedule.getValue(), &getContext());
      if (!file || !llvm::hasSingleElement(file->getBody()->getOperations()) ||
          file->getOps<Schedule>().empty()) {
        m.emitError("jq-tile-to-warp: expected one warp.schedule in ") << schedule;
        return signalPassFailure();
      }
      b.clone(file->getBody()->front());
      return;
    }
    SmallVector<Attribute> open, io, feed, compute, finish, drain, over, roles, before, after;
    auto issue = gpu.get("mma", "issue_warps"), read = gpu.get("mma", "drain_warps");
    int64_t need = gpu.get("registers", "min");
    bool unknown = false, hasMath = false;
    DenseSet<Attribute> late; // actions that depend on a tile
    for (auto a : m.getOps<Action>()) {
      if (a.getDomain() == Domain::tokens || a.getDomain() == Domain::experts) {
        bool input = llvm::none_of(a.getReads().getAsRange<ViewAttr>(), [&](ViewAttr v) {
          return v.getArrival() && llvm::any_of(v.getArrival().getAs<ArrayAttr>("writers"),
                                                [&](Attribute w) { return late.contains(w); });
        });
        if (!input)
          late.insert(a.getId());
        (input ? open : drain).push_back(a.getId());
        (input ? before : after).push_back(a.getGroupAttr());
        continue;
      }
      late.insert(a.getId());
      if (!llvm::is_contained(over, a.getGroupAttr()))
        over.push_back(a.getGroupAttr());
      auto x = view(a.getReads()), y = view(a.getWrites());
      if (x.getPlace() == Place::acc || y.getPlace() == Place::acc) {
        (issue != read && x.getPlace() == Place::acc ? finish : compute).push_back(a.getId());
        hasMath |= a->hasAttr("leaf");
      } else {
        (a.getDomain() == Domain::blocks || x.getPlace() == Place::peer ? io : feed)
            .push_back(a.getId());
        auto d = a->getAttrOfType<DictionaryAttr>("leaf");
        if (!d)
          unknown = true;
        else
          need = std::max(need, integer(d, "registers"));
      }
    }
    auto ref = [&](StringRef name) { return FlatSymbolRefAttr::get(&getContext(), name); };
    auto alloc = gpu.get("registers", "alloc_warps");
    auto workers = issue == read
                       ? issue * integer(m->getAttrOfType<DictionaryAttr>("jq.tile"), "groups")
                       : issue;
    auto threads = (alloc + workers + (issue == read ? 0 : read)) * gpu.get("warp", "lanes");
    auto step = gpu.get("registers", "step"), cap = gpu.get("registers", "per_block");
    auto round = [&](int64_t v) { return std::min(v, gpu.get("registers", "max")) / step * step; };
    auto launch = round(cap / threads);
    int64_t loadRegs = unknown ? launch : llvm::alignTo(need, step);
    auto producers = alloc * gpu.get("warp", "lanes");
    auto mathRegs =
        hasMath ? round((launch * threads - producers * loadRegs) / (threads - producers)) : launch;
    if (mathRegs < gpu.get("registers", "min")) {
      m.emitError("R3 no registers left after allocating ") << loadRegs << " to producers";
      return signalPassFailure();
    }
    auto s = Schedule::create(b, loc, "base", threads, launch);
    b.setInsertionPointToEnd(&s.getBody().emplaceBlock());
    auto role = [&](StringRef name, int warps, int regs) {
      roles.push_back(ref(name));
      return Role::create(b, loc, name, warps, regs);
    };
    Role peer, epilogue;
    if (!io.empty())
      peer = role("io", alloc / 2, loadRegs);
    auto load = role("feed", alloc - (peer ? peer.getWarps() : 0), loadRegs);
    if (issue != read)
      epilogue = role("finish", read, mathRegs);
    auto math = role("compute", workers, mathRegs);
    auto phase = [&](StringRef name, ArrayAttr order = {}) {
      auto p = Phase::create(b, loc, ref(name), order);
      p.getBody().emplaceBlock();
      return p;
    };
    auto assign = [&](Phase p, ArrayRef<Attribute> ids, ArrayRef<Attribute> actions) {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToEnd(&p.getBody().front());
      Do::create(b, loc, b.getArrayAttr(ids), b.getArrayAttr(actions));
    };
    if (!open.empty())
      assign(phase("open", b.getArrayAttr(before)), roles, open);
    auto steady = phase("steady", b.getArrayAttr(over));
    if (peer)
      assign(steady, {peer.getIdAttr()}, io);
    assign(steady, {load.getIdAttr()}, feed);
    assign(steady, {math.getIdAttr()}, compute);
    if (epilogue)
      assign(steady, {epilogue.getIdAttr()}, finish);
    if (!drain.empty())
      assign(phase("drain", b.getArrayAttr(after)), roles, drain);
  }
};
} // namespace
} // namespace jq
