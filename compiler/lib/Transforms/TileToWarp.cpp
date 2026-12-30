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
    SmallVector<Attribute> open, io, feed, compute, finish, drain, over, roles;
    auto issue = gpu.get("mma", "issue_warps"), read = gpu.get("mma", "drain_warps");
    for (auto a : m.getOps<Action>()) {
      if (a.getStage()) {
        auto stage = FlatSymbolRefAttr::get(a.getId().getRootReference());
        if (!llvm::is_contained(over, stage))
          over.push_back(stage);
      }
      switch (a.getKind()) {
      case Kind::count:
      case Kind::encode:
        open.push_back(a.getId());
        break;
      case Kind::copy:
        (view(a.getReads()).getPlace() == Place::peer ? io : feed).push_back(a.getId());
        break;
      case Kind::finish:
        if (issue != read) {
          finish.push_back(a.getId());
          break;
        }
        [[fallthrough]];
      case Kind::mma:
        compute.push_back(a.getId());
        break;
      case Kind::combine:
        drain.push_back(a.getId());
        break;
      }
    }
    auto ref = [&](StringRef name) { return FlatSymbolRefAttr::get(&getContext(), name); };
    auto alloc = gpu.get("registers", "alloc_warps");
    auto workers = issue == read
                       ? issue * integer(m->getAttrOfType<DictionaryAttr>("jq.tile"), "groups")
                       : issue;
    auto threads = (alloc + workers + (issue == read ? 0 : read)) * gpu.get("warp", "lanes");
    auto s = Schedule::create(b, loc, "base", threads, 168);
    b.setInsertionPointToEnd(&s.getBody().emplaceBlock());
    auto role = [&](StringRef name, int warps, int regs) {
      roles.push_back(ref(name));
      return Role::create(b, loc, name, warps, regs);
    };
    Role peer, epilogue;
    if (!io.empty())
      peer = role("io", alloc / 2, 72);
    auto load = role("feed", alloc - (peer ? peer.getWarps() : 0), 72);
    if (issue != read)
      epilogue = role("finish", read, 216);
    auto math = role("compute", workers, 216);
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
    assign(phase("open"), roles, open);
    auto steady = phase("steady", b.getArrayAttr(over));
    if (peer)
      assign(steady, {peer.getIdAttr()}, io);
    assign(steady, {load.getIdAttr()}, feed);
    assign(steady, {math.getIdAttr()}, compute);
    if (epilogue)
      assign(steady, {epilogue.getIdAttr()}, finish);
    assign(phase("drain"), roles, drain);
  }
};
} // namespace
} // namespace jq
