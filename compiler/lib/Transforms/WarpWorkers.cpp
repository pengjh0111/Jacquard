#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/IR.h"
#include "jq/Transforms/Passes.h"
using namespace mlir;
namespace jq {
#define GEN_PASS_DEF_WARPWORKERS
#include "jq/Transforms/Passes.h.inc"
namespace {
class WarpWorkers : public impl::WarpWorkersBase<WarpWorkers> {
  void runOnOperation() override {
    OpBuilder b(&getContext());
    getOperation().walk([&](heddle::warp::Config cfg) {
      auto &body = cfg.getBody().front();
      b.setInsertionPointToEnd(&body);
      for (auto type : body.getOps<heddle::warp::WorkType>()) {
        createOp<heddle::warp::Opcode>(
            b, type.getLoc(),
            {b.getNamedAttr("sym_name",
                            b.getStringAttr("op" + std::to_string(type.getCostIndex()))),
             b.getNamedAttr("code", type.getCostIndexAttr()),
             b.getNamedAttr("worktype", FlatSymbolRefAttr::get(type.getSymNameAttr()))});
      }
    });
  }
};
} // namespace
} // namespace jq
