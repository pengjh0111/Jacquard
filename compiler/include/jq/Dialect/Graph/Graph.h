#ifndef JQ_DIALECT_GRAPH_GRAPH_H
#define JQ_DIALECT_GRAPH_GRAPH_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "jq/Dialect/Graph/GraphDialect.h.inc"
#include "jq/Dialect/Graph/GraphEnums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "jq/Dialect/Graph/GraphAttrs.h.inc"
#define GET_TYPEDEF_CLASSES
#include "jq/Dialect/Graph/GraphTypes.h.inc"
#define GET_OP_CLASSES
#include "jq/Dialect/Graph/GraphOps.h.inc"

#endif
