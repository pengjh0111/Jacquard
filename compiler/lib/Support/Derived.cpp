#include "jq/Support/Derived.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <bit>

using namespace jq;

llvm::Error LayerShape::validate() const {
  if (!dtype.isBF16() && !dtype.isF16())
    return llvm::createStringError("jq-graph-to-tile: expected bf16 or f16 element type");
  int64_t elementBytes = dtype.getIntOrFloatBitWidth() / 8;
  int64_t bk = panelBytes / elementBytes;
  for (auto [name, dimension] :
       {std::pair{"hidden", hidden}, std::pair{"intermediate", intermediate},
        std::pair{"shared.intermediate", sharedIntermediate.value_or(bk)}}) {
    if (dimension % bk != 0)
      return llvm::createStringError("jq-graph-to-tile: %s=%lld must be divisible by BK=%lld", name,
                                     (long long)dimension, (long long)bk);
  }
  if (buckets.empty())
    return llvm::createStringError("jq.buckets is empty");
  return llvm::Error::success();
}
