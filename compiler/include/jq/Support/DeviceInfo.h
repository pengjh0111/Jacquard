#ifndef JQ_SUPPORT_DEVICEINFO_H
#define JQ_SUPPORT_DEVICEINFO_H

#include "jq/Support/TargetSpec.h"

namespace jq {
struct DeviceInfo {
  ComputeCapability capability;
  int64_t numSms, smemPerBlockOptin, l2Bytes, regsPerSm;

  static llvm::Expected<DeviceInfo> read(mlir::DictionaryAttr attrs, llvm::StringRef source);
  llvm::Error verify(const TargetSpec &target, llvm::StringRef source) const;
};
} // namespace jq

#endif
