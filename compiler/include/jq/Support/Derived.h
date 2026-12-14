#ifndef JQ_SUPPORT_DERIVED_H
#define JQ_SUPPORT_DERIVED_H

#include "jq/Support/DeviceInfo.h"
#include "jq/Support/Policy.h"
#include "mlir/IR/Types.h"

namespace jq {
inline constexpr int64_t warpSize = 32;
inline constexpr int64_t warpsPerGroup = 4;
inline constexpr int64_t threadsPerGroup = warpSize * warpsPerGroup;

struct LayerShape {
  int64_t hidden, intermediate, experts, topK;
  std::optional<int64_t> sharedIntermediate;
  mlir::Type dtype;
  llvm::ArrayRef<int64_t> buckets;
};

struct RegisterBudget {
  bool realloc;
  int64_t producerRegs, computeRegs, threads;
  static llvm::Expected<RegisterBudget> get(const TargetSpec &, const Policy &);
  int64_t width(const TargetSpec &, const Policy &, int64_t states) const;
};
struct Derived {
  bool realloc;
  int64_t elementBytes, bk, bm, bmw, kbH, kbI, kbIs, r, s, g13, g2, g13s;
  int64_t producerRegs, computeRegs, nReg, nMax, bMax, threads, grid;
  std::vector<int64_t> templates;

  static llvm::Expected<Derived> compute(const LayerShape &layer, const TargetSpec &target,
                                         const DeviceInfo &device, const Policy &policy);
};
} // namespace jq

#endif
