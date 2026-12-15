#ifndef JQ_SUPPORT_POLICY_H
#define JQ_SUPPORT_POLICY_H

#include "llvm/Support/Error.h"
#include <cstdint>
#include <vector>

namespace mlir {
class DictionaryAttr;
}

namespace jq {
struct Policy {
  struct {
    int64_t bkBytes;
  } tile;
  struct {
    int64_t maxSplits, gemvMax, splits;
    std::string form;
  } router;
  struct {
    int64_t computeWgs, producerRegs, computeReserveRegs;
  } warps;
  struct {
    int64_t smem, workspace;
  } align;
  struct {
    std::vector<int64_t> pageK;
    int64_t minDepth;
    std::vector<int64_t> actDepth;
  } ring;
  struct {
    int64_t replicateMax, taskTokens;
  } select;
  std::vector<int64_t> states, widths;
  bool fit;
  int64_t receiveSlots;
  int64_t actWarps, mmaInflight, pair, depth;
  bool residentUp, residentDown;
  int64_t pairMin, combineBlock, clusterSize;
  int64_t snapCta, snapCluster, snapGlobal, pushMax;
  std::vector<bool> temporal, prefixRing;
  int64_t prefixPages;
  int64_t timeoutMs, recordsPerWarp;

  static llvm::Expected<Policy> read(mlir::DictionaryAttr attrs, llvm::StringRef source);
};
} // namespace jq

#endif
