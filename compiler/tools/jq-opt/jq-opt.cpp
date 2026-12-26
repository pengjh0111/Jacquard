#include "jq/Dialect/Graph/Graph.h"
#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Tile/Tile.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

namespace jq {
void registerTestRename();
void registerTestCostModel();
} // namespace jq

int main(int argc, char **argv) {
  jq::registerJqPasses();
  jq::registerTestRename();
  jq::registerTestCostModel();
  mlir::DialectRegistry registry;
  registry.insert<heddle::dynamic_graph::DynamicGraphDialect, heddle::tileview::TileViewDialect,
                  heddle::warp::WarpDialect, heddle::execplan::ExecPlanDialect,
                  mlir::func::FuncDialect>();
  return mlir::asMainReturnCode(mlir::MlirOptMain(argc, argv, "Jacquard IR optimizer", registry));
}
