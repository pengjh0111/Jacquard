#include "jq/Dialect/Warp/Warp.h"
#include "mlir/IR/Builders.h"
using namespace mlir;
#include "jq/Dialect/Warp/WarpDialect.cpp.inc"
#define GET_OP_CLASSES
#include "jq/Dialect/Warp/WarpOps.cpp.inc"
namespace heddle::warp {
void WarpDialect::initialize() { addOperations<Schedule, Role, Phase, Do>(); }
} // namespace heddle::warp
