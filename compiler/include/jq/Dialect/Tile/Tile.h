#ifndef JQ_DIALECT_TILE_TILE_H
#define JQ_DIALECT_TILE_TILE_H

#include "jq/Dialect/Graph/Graph.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"

#include "jq/Dialect/Tile/TileDialect.h.inc"
#include "jq/Dialect/Tile/TileEnums.h.inc"
#define GET_ATTRDEF_CLASSES
#include "jq/Dialect/Tile/TileAttrs.h.inc"
#define GET_OP_CLASSES
#include "jq/Dialect/Tile/TileOps.h.inc"

namespace heddle::tileview {
inline constexpr int64_t page = 128;
inline ViewAttr view(mlir::ArrayAttr views, unsigned index = 0) {
  return llvm::cast<ViewAttr>(views[index]);
}
inline ViewAttr change(ViewAttr v, Place place, Rows rows, Axis axis, mlir::StringAttr link = {},
                       mlir::DictionaryAttr arrival = {}) {
  return ViewAttr::get(v.getContext(), v.getBuffer(), rows, v.getStorage(), axis, v.getStart(),
                       v.getWidth(), place, v.getElement(), v.getScale(), link, arrival);
}
inline int64_t split(Action a) {
  auto value = a->getAttrOfType<mlir::IntegerAttr>("split");
  return value ? value.getInt() : 1;
}
} // namespace heddle::tileview
#endif
