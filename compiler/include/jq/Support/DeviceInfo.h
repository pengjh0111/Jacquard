#pragma once
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/Support/Error.h"

namespace jq {
struct DeviceInfo {
  int64_t sms, ranks;
  llvm::Error verify() const;
};
} // namespace jq
