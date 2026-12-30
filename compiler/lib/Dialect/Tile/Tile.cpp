#include "jq/Dialect/Tile/Tile.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"
using namespace mlir;
#include "jq/Dialect/Tile/TileDialect.cpp.inc"
#include "jq/Dialect/Tile/TileEnums.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "jq/Dialect/Tile/TileAttrs.cpp.inc"
#define GET_OP_CLASSES
#include "jq/Dialect/Tile/TileOps.cpp.inc"

namespace heddle::tileview {
void TileViewDialect::initialize() {
  addAttributes<KindAttr, DomainAttr, ViewAttr>();
  addOperations<Action, Buffer>();
}
LogicalResult ViewAttr::verify(function_ref<InFlightDiagnostic()> diag, FlatSymbolRefAttr buffer,
                               Rows, Rows, Axis, int64_t start, int64_t width, Place place,
                               Type element, DenseI64ArrayAttr scale, StringAttr link,
                               DictionaryAttr) {
  if ((place == Place::peer) != bool(link) || (link && link.empty()))
    return diag() << "invalid peer link for " << buffer;
  if (start < 0 || width <= 0 || width > page)
    return diag() << "invalid page columns " << start << ", " << width;
  if (isa<Float8E4M3FNType>(element) ? (scale.size() != 2 || scale[0] <= 0 || scale[1] <= 0)
                                     : !scale.empty())
    return diag() << "invalid scale for " << element;
  return success();
}
LogicalResult Action::verify() {
  if (getReads().empty() || getWrites().empty())
    return emitOpError("empty page list for ") << getId();
  if (!getScalar().empty() && getKind() != Kind::finish)
    return emitOpError("unexpected scalar region on ") << getId();
  return success();
}
} // namespace heddle::tileview
