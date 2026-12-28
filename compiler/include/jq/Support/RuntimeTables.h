#pragma once
#include "jq/Support/CostModel.h"
#include "llvm/Support/JSON.h"
#include <optional>

namespace jq {
struct Capabilities;
struct Pricing {
  int64_t h, inner, shared, experts, k, maxTokens, workers, sms, inflight, slots, depth, prime, upK,
      downK;
  int64_t outer, resident;
  bool internal, dual;
  std::vector<bool> delegated;
  int64_t frames = 1;
  bool sampleOpening = false, materializeRoutes = false;
  const llvm::json::Array *selected = nullptr;
  llvm::StringRef activation = "auto";
  bool compareSupply = false;
  bool record = false;
};
struct RuntimeTables {
  // Resolve a structurally validated schedule after either a typed edit or import.
  llvm::Error resolve(Capabilities &cfg, bool verify = false);
  std::vector<bool> providers;
  llvm::json::Array lookups;
  static std::vector<double> demand(llvm::StringRef route, int64_t experts, int64_t k);
  llvm::json::Array strategy, mode, targets, hysteresis, predictions;
  llvm::json::Array page, upSource, fixed, merge, routes;
  int64_t minimum = 1, moveLimit = 1, future = 0;
  int64_t switchCost = 0, rate = 0, threshold = 0, spin = 0;
  llvm::Error build(const CostModel &cost, Pricing p, const llvm::json::Array &entries,
                    const llvm::json::Array &variants, const llvm::json::Array *forced = nullptr);
};
} // namespace jq
