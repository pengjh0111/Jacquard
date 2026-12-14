#ifndef JQ_SUPPORT_OPREGISTRY_H
#define JQ_SUPPORT_OPREGISTRY_H

#include "jq/Support/TargetSpec.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/Support/Error.h"

namespace jq {
class OpRegistry {
public:
  OpRegistry(mlir::ArrayAttr entries, mlir::DictionaryAttr target, const TargetSpec &capabilities)
      : entries(entries), target(target), capabilities(capabilities) {}

  llvm::Expected<mlir::DictionaryAttr> select(llvm::StringRef microOp,
                                              llvm::ArrayRef<mlir::NamedAttribute> parameters = {},
                                              llvm::ArrayRef<int64_t> templates = {},
                                              int64_t topK = 0, int64_t experts = 0,
                                              llvm::StringRef detail = {}) const;

private:
  mlir::ArrayAttr entries;
  mlir::DictionaryAttr target;
  const TargetSpec &capabilities;
};
} // namespace jq

#endif
