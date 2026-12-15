#ifndef JQ_SUPPORT_DERIVED_H
#define JQ_SUPPORT_DERIVED_H

#include "jq/Support/DeviceInfo.h"
#include "jq/Support/Policy.h"
#include "mlir/IR/Types.h"

namespace jq {
inline constexpr int64_t warpSize = 32;
inline constexpr int64_t warpsPerGroup = 4;
inline constexpr int64_t threadsPerGroup = warpSize * warpsPerGroup;

// Both activation contracts require a SWIZZLE_128B panel.
inline constexpr int64_t panelBytes = 128;
struct LayerShape {
  int64_t hidden, intermediate, experts, topK;
  std::optional<int64_t> sharedIntermediate;
  mlir::Type dtype;
  llvm::ArrayRef<int64_t> buckets;
  llvm::Error validate() const;
};

struct RegisterBudget {
  bool realloc;
  int64_t producerRegs, computeRegs, threads;
  static llvm::Expected<RegisterBudget> get(const TargetSpec &, const Policy &);
  int64_t width(const TargetSpec &, const Policy &, int64_t states) const;
};
} // namespace jq

#endif
