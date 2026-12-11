#include "jq/Transforms/Passes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  jq::registerJqPasses();
  mlir::DialectRegistry registry;
  return mlir::asMainReturnCode(mlir::MlirOptMain(argc, argv, "Jacquard IR optimizer", registry));
}
