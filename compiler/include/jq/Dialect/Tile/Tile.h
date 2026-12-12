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
#define GET_TYPEDEF_CLASSES
#include "jq/Dialect/Tile/TileTypes.h.inc"
#define GET_OP_CLASSES
#include "jq/Dialect/Tile/TileOps.h.inc"

namespace jq::tile {
mlir::ParseResult parseDomain(mlir::AsmParser &, mlir::ArrayAttr &);
void printDomain(mlir::AsmPrinter &, mlir::Operation *, mlir::ArrayAttr);
mlir::ParseResult parseKRange(mlir::AsmParser &, KRangeAttr &);
void printKRange(mlir::AsmPrinter &, mlir::Operation *, KRangeAttr);
mlir::ParseResult parseIndex(mlir::AsmParser &, IndexAttr &);
void printIndex(mlir::AsmPrinter &, mlir::Operation *, IndexAttr);
} // namespace jq::tile

#endif
