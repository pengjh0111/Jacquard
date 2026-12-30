#ifndef JQ_DIALECT_WARP_WARP_H
#define JQ_DIALECT_WARP_WARP_H

#include "jq/Dialect/Tile/Tile.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"

#include "jq/Dialect/Warp/WarpDialect.h.inc"
#define GET_OP_CLASSES
#include "jq/Dialect/Warp/WarpOps.h.inc"

#endif
