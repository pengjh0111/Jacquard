#include "jq/Dialect/Graph/Graph.h"
#include "jq/Dialect/Tile/Tile.h"
#include "jq/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  jq::registerJqPasses();
  mlir::DialectRegistry registry;
  registry.insert<heddle::tileview::TileViewDialect, heddle::dynamic_graph::DynamicGraphDialect,
                  mlir::func::FuncDialect, mlir::arith::ArithDialect, mlir::math::MathDialect>();
  return mlir::asMainReturnCode(mlir::MlirOptMain(argc, argv, "Jacquard IR optimizer", registry));
}
