#include "jq/Dialect/Graph/Graph.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"
using namespace mlir;
#include "jq/Dialect/Graph/GraphDialect.cpp.inc"
#include "jq/Dialect/Graph/GraphEnums.cpp.inc"

namespace heddle::dynamic_graph {
static ParseResult parseShape(AsmParser &p, SmallVectorImpl<int64_t> &shape, Type &ty) {
  return failure(p.parseDimensionList(shape, false) || p.parseType(ty));
}
static void printShape(AsmPrinter &p, ArrayRef<int64_t> shape, Type ty) {
  for (auto dim : shape)
    p << dim << "x";
  p << ty;
}
} // namespace heddle::dynamic_graph
#define GET_TYPEDEF_CLASSES
#include "jq/Dialect/Graph/GraphTypes.cpp.inc"
#define GET_OP_CLASSES
#include "jq/Dialect/Graph/GraphOps.cpp.inc"
namespace heddle::dynamic_graph {
void DynamicGraphDialect::initialize() {
  addTypes<RowsType, WeightType>();
  addOperations<
#define GET_OP_LIST
#include "jq/Dialect/Graph/GraphOps.cpp.inc"
      >();
}
static LogicalResult verifyMatrix(function_ref<InFlightDiagnostic()> diag, ArrayRef<int64_t> dims,
                                  Type ty, ArrayRef<int64_t> scale, unsigned rank) {
  if (dims.size() != rank || llvm::any_of(dims, [](auto n) { return n <= 0; }))
    return diag() << "invalid shape " << dims;
  if (isa<Float8E4M3FNType>(ty)) {
    if (scale.size() != 2 || scale[0] <= 0 || scale[1] <= 0)
      return diag() << "invalid e4m3 scale " << scale;
  } else if (!scale.empty() || (!ty.isBF16() && !(rank == 1 && ty.isF32())))
    return diag() << "unsupported encoding " << ty;
  return success();
}
LogicalResult RowsType::verify(function_ref<InFlightDiagnostic()> diag, RowDomain,
                               ArrayRef<int64_t> dims, Type ty, ArrayRef<int64_t> scale) {
  return verifyMatrix(diag, dims, ty, scale, 1);
}
LogicalResult WeightType::verify(function_ref<InFlightDiagnostic()> diag, WeightDomain,
                                 ArrayRef<int64_t> dims, Type ty, ArrayRef<int64_t> scale) {
  return verifyMatrix(diag, dims, ty, scale, 2);
}
LogicalResult Encode::verify() {
  auto a = getInput().getType(), b = getOut().getType();
  if (a.getDomain() != b.getDomain() || a.getShape() != b.getShape() || a == b)
    return emitOpError("invalid encoding change to ") << b;
  return success();
}
static bool validIds(RankedTensorType ids) {
  return ids.getRank() == 2 && ids.getDimSize(1) > 0 && ids.getElementType().isInteger(32);
}
LogicalResult Exchange::verify() {
  auto a = getInput().getType(), b = getOut().getType();
  if (a.getDomain() != RowDomain::token || b.getDomain() != RowDomain::routed ||
      a.getShape() != b.getShape() || a.getElementType() != b.getElementType() ||
      a.getScale() != b.getScale() || !validIds(getIds().getType()))
    return emitOpError("invalid routed rows or ids ") << b;
  return success();
}
LogicalResult Contract::verify() {
  auto a = getInput().getType(), b = getOut().getType();
  auto w = getWeight().getType();
  if ((w.getDomain() == WeightDomain::expert) != (a.getDomain() == RowDomain::routed) ||
      a.getShape()[0] != w.getShape()[1] || b.getShape()[0] != w.getShape()[0] ||
      !b.getElementType().isF32() || a.getDomain() != b.getDomain())
    return emitOpError("incompatible contraction ") << a << " and " << w;
  return success();
}
LogicalResult Map::verify() {
  auto a = getInput().getType(), b = getOut().getType();
  if (!getSplit() || getSplit() > 2 || getBody().empty() ||
      getBody().front().getNumArguments() != getSplit() ||
      !llvm::all_of(getBody().front().getArgumentTypes(), [](Type t) { return t.isF32(); }) ||
      !isa<Yield>(getBody().front().getTerminator()) ||
      a.getShape()[0] != b.getShape()[0] * int64_t(getSplit()) || !a.getElementType().isF32() ||
      !b.getElementType().isF32() || a.getDomain() != b.getDomain())
    return emitOpError("invalid f32 split ") << getSplit();
  return success();
}
LogicalResult Reduce::verify() {
  auto a = getInput().getType(), b = getOut().getType();
  auto ids = getIds().getType(), weights = getWeights().getType();
  if (!validIds(ids) || weights.getShape() != ids.getShape() || !weights.getElementType().isF32() ||
      a.getDomain() != RowDomain::routed || b.getDomain() != RowDomain::token ||
      a.getShape() != b.getShape() || !a.getElementType().isBF16() || !b.getElementType().isBF16())
    return emitOpError("invalid reduction to ") << b;
  if (auto shared = getShared()) {
    auto s = cast<RowsType>(shared.getType());
    if (s.getDomain() != RowDomain::token || s.getShape() != b.getShape() ||
        !s.getElementType().isBF16())
      return emitOpError("invalid shared output ") << s;
  }
  return success();
}
} // namespace heddle::dynamic_graph
