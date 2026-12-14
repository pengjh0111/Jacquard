#ifndef JQ_SUPPORT_DEVICEINFO_H
#define JQ_SUPPORT_DEVICEINFO_H

#include "jq/Support/TargetSpec.h"
#include <map>

namespace jq {
struct DeviceInfo {
  ComputeCapability capability;
  int64_t numSms, smemPerBlockOptin, l2Bytes, regsPerSm;

  std::string name, driverVersion;
  int64_t smClockKHz, memClockKHz;
  bool cooperative;
  std::map<int64_t, int64_t> maxActiveClusters;

  std::string key() const;
  static llvm::Expected<DeviceInfo> read(mlir::DictionaryAttr attrs, llvm::StringRef source);
  llvm::Error verify(const TargetSpec &target, llvm::StringRef source) const;
};
} // namespace jq

#endif
