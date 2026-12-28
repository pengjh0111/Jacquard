#pragma once
#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"
#include <array>
#include <map>
#include <vector>

namespace jq {
struct DeviceInfo;
class CostModel {
  struct Table {
    std::vector<std::vector<double>> axes;
    std::vector<double> values;
  };
  std::map<std::string, Table> tables;

public:
  // PageK, D, preissue, N, S, token-major, sharing, source, delegated, full grid.
  using FragmentKey = std::array<int64_t, 10>;
  std::map<FragmentKey, double> fragments;
  static llvm::Expected<CostModel> read(llvm::StringRef path, const DeviceInfo &device,
                                        bool sampleOpening = false);
  std::string services(int64_t upK, int64_t downK, int64_t depth) const;
  static llvm::Expected<CostModel> parse(llvm::StringRef groups);
  llvm::Expected<double> query(llvm::StringRef key, llvm::ArrayRef<double> point = {}) const;
  llvm::Expected<double> dispatchBytes(double count) const;
  llvm::Expected<double> dispatchEntry(double count) const;
  llvm::Expected<double> opening(unsigned hidden, unsigned experts, unsigned k, bool internal,
                                 bool mma, unsigned splits, double batch) const;
};
} // namespace jq
