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
    int64_t bm, bkBytes;
  } tile;
  struct {
    int64_t chainMax, topkTask, combineTask;
    std::vector<int64_t> templates;
  } tokens;
  struct {
    int64_t kblocksPerTask;
  } router;
  struct {
    int64_t weightStages, actStages, taskSlots;
  } pipeline;
  struct {
    int64_t computeWgs, producerRegs, computeReserveRegs;
  } warps;
  struct {
    int64_t smem, workspace;
  } align;
  int64_t combineBlock;
  int64_t timeoutMs, recordsPerWarp;

  static llvm::Expected<Policy> read(mlir::DictionaryAttr attrs, llvm::StringRef source);
};
} // namespace jq

#endif
