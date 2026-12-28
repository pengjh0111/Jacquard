#pragma once
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/DeviceInfo.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/Support/JSON.h"

namespace jq {
struct Capabilities {
  llvm::json::Object document, declaredPrices;
  unsigned singleRowPhases = 0;
  struct {
    bool target = false, minimum = false, threshold = false, hysteresis = false, future = false;
  } requested;
  bool reprice = false;
  // Offsets in uint32_t words in the device table.
  enum Header {
    Spin,
    Scan,
    Timeout,
    Sigma,
    Phi,
    Delay,
    Minimum,
    Poll,
    Future,
    Preissue,
    PreissueCount,
    Borrow,
    Masks
  };
  int64_t workers, maxTokens, groups, threads, pageK, downK, unitBytes, inflight, depth, active,
      slots, actSlots, reserve, reserveAct, slotBytes, actBytes, maxWidth, maxParts, prefix, smem,
      registers, timeout, traceRecords, residentBytes;
  std::vector<int64_t> outerWidths, streamCaps, tokenRows, weightPairs, activationPairs;
  bool paired() const { return !weightPairs.empty() || !activationPairs.empty(); }
  int64_t lowCap, highCap, controllers, inbox;
  struct Entry {
    int64_t first, last;
    std::vector<int64_t> widths;
  };
  std::vector<Entry> entries;
  int64_t feedOffset() const { return modesOffset() + 4 + 256; }
  int64_t controlOffset() const { return feedOffset() + 256; }
  int64_t modesOffset() const { return variantOffset() + (recordStride + 1) * 6 * entries.size(); }
  int64_t splits;
  int64_t recordStride;
  bool sliced, direct, pdl, routeMma, routeRows;
  std::vector<int64_t> widths, caps;
  std::vector<uint32_t> words;
  int64_t loadsOffset() const { return Masks + threads / 32; }
  int64_t targetOffset() const { return loadsOffset() + 2 * workers; }
  int64_t variantOffset() const { return targetOffset() + maxTokens + 1; }
  static int64_t metadataBytes(int64_t experts, int64_t workers, int64_t threads, int64_t active,
                               int64_t depth, int64_t slots, int64_t actSlots, int64_t units);
  std::string dump() const;
  std::string binary() const;
  llvm::Error patch(llvm::StringRef file, bool runtimeOnly);
  llvm::Error validate();
  llvm::Error bindWorkers(heddle::warp::Config config, bool finalize);
  static llvm::Expected<Capabilities> from(mlir::ModuleOp module);
  static llvm::Expected<Capabilities> read(llvm::StringRef text);
};
} // namespace jq
