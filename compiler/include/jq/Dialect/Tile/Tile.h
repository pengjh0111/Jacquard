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
struct HiddenLayout {
  int64_t pitch, elementBytes, prefixBytes;
  llvm::ArrayRef<int64_t> segments;
  int64_t bytes(int64_t rows) const { return prefixBytes + rows * pitch * elementBytes; }
};
mlir::FailureOr<HiddenLayout> routedHiddenLayout(Layer layer);
using DependencyVisitor = llvm::function_ref<void(mlir::Operation *, mlir::Operation *,
                                                  mlir::FlatSymbolRefAttr, Granularity, Goal)>;
mlir::LogicalResult visitDependencies(Layer layer, DependencyVisitor edge);
} // namespace heddle::tileview
#endif
