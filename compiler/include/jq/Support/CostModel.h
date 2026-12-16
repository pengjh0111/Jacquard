#ifndef JQ_SUPPORT_COSTMODEL_H
#define JQ_SUPPORT_COSTMODEL_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"
#include <map>
#include <vector>

namespace jq {
struct RingChoice {
  int64_t pageK, depth, bytes;
  double rate;
  int64_t actDepth, shared;
};

struct RingCandidate {
  int64_t pageK, bytesPerPage, maxDepth, actDepth, fixedBytes;
};

struct UnitShape {
  llvm::StringRef line;
  int64_t width, states, pageK;
  llvm::StringRef mode;
  int64_t pair;
  bool first;
};

class CostModel {
  struct Table {
    std::vector<std::vector<double>> axes;
    std::vector<double> values;
  };
  std::map<std::string, Table> tables;
  llvm::Expected<double> query(llvm::StringRef key, llvm::ArrayRef<double> point = {}) const;

public:
  static llvm::Expected<CostModel> parse(llvm::StringRef groups);
  llvm::Expected<double> streamRate(double pageBytes, double inflightBytes,
                                    double activeFraction) const;
  llvm::Expected<double> firstPage(llvm::StringRef level) const;
  llvm::Expected<double> stepTime(llvm::StringRef projection, double states, double n,
                                  llvm::StringRef source) const;
  llvm::Expected<UnitShape> sample(UnitShape requested) const;
  llvm::Expected<double> unitCost(UnitShape shape) const;
  llvm::Expected<double> commandOverhead(UnitShape shape) const;
  llvm::Expected<double> finishCost(UnitShape shape) const;
  llvm::Expected<double> prologueTime(double batch, llvm::StringRef mode, llvm::StringRef form,
                                      int64_t splits, llvm::StringRef placement) const;
  llvm::Expected<double> planTime(double batch, double active, llvm::StringRef rule,
                                  llvm::StringRef order, bool claims) const;
  llvm::Expected<double> dispatchBytes(double widthCount) const;
  llvm::Expected<double> dispatchPenalty(double widthCount, double codeBytes) const;
  llvm::Expected<double> hop(llvm::StringRef scope) const;
  llvm::Expected<double> claim(bool contended = false) const;
  llvm::Expected<double> move(llvm::StringRef path, double bytes) const;
  llvm::Expected<double> reduce(llvm::StringRef mechanism, double producers, double bytes) const;
  llvm::Expected<double> retention(llvm::StringRef policy, double setBytes, double ageNs) const;
  llvm::Expected<double> shareRatio(double consumers, double paceNs,
                                    llvm::StringRef placement) const;
  llvm::Expected<double> launchGap() const;
  llvm::Expected<double> pdlOffset() const;
  llvm::Expected<RingChoice> selectRing(llvm::ArrayRef<RingCandidate> candidates, int64_t groups,
                                        int64_t minDepth) const;
};
} // namespace jq
#endif
