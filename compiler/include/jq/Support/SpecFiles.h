#ifndef JQ_SUPPORT_SPECFILES_H
#define JQ_SUPPORT_SPECFILES_H

#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/Support/Error.h"

namespace jq {
llvm::Expected<mlir::DictionaryAttr> readYaml(mlir::MLIRContext *context, llvm::StringRef path);
llvm::Expected<mlir::DictionaryAttr> readJson(mlir::MLIRContext *context, llvm::StringRef path);
} // namespace jq

#endif
