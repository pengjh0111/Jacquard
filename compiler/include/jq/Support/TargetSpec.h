#ifndef JQ_SUPPORT_TARGETSPEC_H
#define JQ_SUPPORT_TARGETSPEC_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mlir {
class DictionaryAttr;
}

namespace jq {
struct DiscreteRange {
  int64_t min, max, step;
  bool contains(int64_t value) const {
    return value >= min && value <= max && (value - min) % step == 0;
  }
};

using ComputeCapability = std::array<int64_t, 2>;

struct TargetSpec {
  std::string name, nvccArch;
  ComputeCapability capability;
  struct {
    std::string family;
    int64_t m, kBytes, accRowPairStride;
    DiscreteRange n;
    std::vector<std::string> operandSources;
    struct Kind {
      std::string a, b, acc;
    };
    std::vector<Kind> kinds;
  } mma;
  struct {
    bool tma, tmaMulticast, bulk, cpAsync;
  } copy;
  std::optional<int64_t> clusterMax;
  struct {
    int64_t filePerSm, maxPerThread, allocStep;
    std::optional<DiscreteRange> realloc;
  } regs;
  int64_t smemPerCtaMax, threadsPerCtaMax;

  static llvm::Expected<TargetSpec> read(mlir::DictionaryAttr attrs, llvm::StringRef source);
};
} // namespace jq

#endif
