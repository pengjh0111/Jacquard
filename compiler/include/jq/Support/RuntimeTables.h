#pragma once
#include "jq/Support/CostModel.h"
#include "llvm/Support/JSON.h"
#include <optional>

namespace jq {
struct Pricing {
  int64_t h, inner, shared, experts, k, maxTokens, workers, sms, inflight, slots, clock;
  int64_t minRows, leaseWaves, outer, resident;
  bool internal, dual;
};
struct RuntimeTables {
  static std::vector<double> demand(llvm::StringRef route, int64_t experts, int64_t k);
  llvm::json::Array strategy, mode, targets, hysteresis, predictions;
  int64_t page[2]{}, fixed[2]{}, merge[2]{};
  int64_t switchCost = 0, rate = 0, threshold = 0, spin = 0;
  bool mmaRoute = false;
  llvm::Error build(const CostModel &cost, Pricing p, const llvm::json::Array &entries,
                    const llvm::json::Array &variants, std::optional<bool> route = std::nullopt);
};
} // namespace jq
