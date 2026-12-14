#ifndef JQ_SUPPORT_CALIBRATION_H
#define JQ_SUPPORT_CALIBRATION_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"
#include <string>

namespace jq {
struct DeviceInfo;

// Preserve a validated snapshot for replay of a standalone pass in jq-opt.
llvm::Expected<std::string> loadCalibration(llvm::StringRef path, const DeviceInfo &device,
                                            llvm::ArrayRef<llvm::StringRef> groups);
} // namespace jq
#endif
