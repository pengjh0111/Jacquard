#ifndef JQ_SUPPORT_IR_H
#define JQ_SUPPORT_IR_H

#include "mlir/IR/Builders.h"

namespace jq {
template <class Op>
Op createOp(mlir::OpBuilder &builder, mlir::Location loc,
            llvm::ArrayRef<mlir::NamedAttribute> attrs, mlir::ValueRange operands = {},
            mlir::TypeRange results = {}, bool region = false) {
  mlir::OperationState state(loc, Op::getOperationName());
  state.addAttributes(attrs);
  state.addOperands(operands);
  state.addTypes(results);
  if (region)
    state.addRegion()->emplaceBlock();
  return llvm::cast<Op>(builder.create(state));
}

inline int64_t integer(mlir::DictionaryAttr record, llvm::StringRef key) {
  return record.getAs<mlir::IntegerAttr>(key).getInt();
}

inline llvm::StringRef string(mlir::DictionaryAttr record, llvm::StringRef key) {
  return record.getAs<mlir::StringAttr>(key).getValue();
}
} // namespace jq

#endif
