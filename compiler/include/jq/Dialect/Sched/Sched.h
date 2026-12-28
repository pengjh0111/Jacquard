#ifndef JQ_DIALECT_SCHED_SCHED_H
#define JQ_DIALECT_SCHED_SCHED_H

#include "jq/Dialect/Tile/Tile.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"

#include "jq/Dialect/Sched/SchedDialect.h.inc"
#include "jq/Dialect/Sched/SchedEnums.h.inc"
#define GET_ATTRDEF_CLASSES
#include "jq/Dialect/Sched/SchedAttrs.h.inc"
#define GET_OP_CLASSES
#include "jq/Dialect/Sched/SchedOps.h.inc"

namespace jq {
struct Capabilities;
struct TargetSpec;
} // namespace jq

namespace heddle::warp {
class Config;
}
namespace heddle::execplan {
struct RoutedBindings {
  int64_t bands, stride, parts;
};
mlir::FailureOr<RoutedBindings> bindLines(warp::Config config, const jq::Capabilities &c,
                                          const jq::TargetSpec &target);

struct Storage {
  mlir::DictionaryAttr events, workspace, smem;
  int64_t bytes;
};
mlir::FailureOr<Storage> deriveStorage(tileview::Layer layer, const jq::Capabilities &capabilities,
                                       const jq::TargetSpec &target, int64_t bands, bool trace);
} // namespace heddle::execplan

#endif
