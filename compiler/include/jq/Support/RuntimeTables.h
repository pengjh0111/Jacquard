#pragma once
#include "jq/Support/CostModel.h"
#include "llvm/Support/JSON.h"
#include <optional>

namespace jq {
struct Pricing {
  int64_t h, inner, shared, experts, k, maxTokens, workers, sms, inflight, slots, depth, prime, upK,
      downK;
  int64_t outer, resident;
  bool internal, dual;
  std::vector<bool> delegated;
  int64_t splits = 0, frames = 1;
  bool sampleOpening = false;
};
struct RuntimeTables {
  static std::vector<double> demand(llvm::StringRef route, int64_t experts, int64_t k);
  llvm::json::Array strategy, mode, targets, hysteresis, predictions;
  llvm::json::Array page, fixed, merge;
  int64_t splits = 1, minimum = 1, moveLimit = 1, future = 0;
  int64_t switchCost = 0, rate = 0, threshold = 0, spin = 0;
  bool mmaRoute = false;
  llvm::Error build(const CostModel &cost, Pricing p, const llvm::json::Array &entries,
                    const llvm::json::Array &variants, std::optional<bool> route = std::nullopt);
};
} // namespace jq
