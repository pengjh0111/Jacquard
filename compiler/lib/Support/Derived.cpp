#include "jq/Support/Derived.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <bit>

using namespace jq;

llvm::Error LayerShape::validate(const Policy &policy) const {
  if (!dtype.isBF16() && !dtype.isF16())
    return llvm::createStringError("jq-graph-to-tile: expected bf16 or f16 element type");
  int64_t elementBytes = dtype.getIntOrFloatBitWidth() / 8;
  if (policy.tile.bkBytes % elementBytes != 0)
    return llvm::createStringError(
        "jq-graph-to-tile: tile.bk_bytes=%lld is not aligned to %lld bytes",
        (long long)policy.tile.bkBytes, (long long)elementBytes);
  int64_t bk = policy.tile.bkBytes / elementBytes;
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

llvm::Expected<RegisterBudget> RegisterBudget::get(const TargetSpec &target, const Policy &policy) {
  RegisterBudget d{};
  d.threads = threadsPerGroup * (1 + policy.warps.computeWgs);

  if (d.threads > target.threadsPerCtaMax)
    return llvm::createStringError("jq-graph-to-tile: threads=%lld exceeds target limit %lld",
                                   (long long)d.threads, (long long)target.threadsPerCtaMax);
  int64_t step = target.regs.allocStep;
  d.realloc = target.has({"regs.realloc"});
  if (d.realloc) {
    d.producerRegs = policy.warps.producerRegs;
    const auto &realloc = *target.regs.realloc;
    step = realloc.step;
    // setmaxnreg redistributes the allocation of whole register quanta
    // shared equally at launch. A remainder cannot fund an increase.
    auto initial = target.regs.filePerSm / d.threads / step * step;
    auto available = initial * (1 + policy.warps.computeWgs) - d.producerRegs;
    d.computeRegs = std::min(realloc.max, available / policy.warps.computeWgs);
  } else {
    d.computeRegs = std::min(target.regs.maxPerThread, target.regs.filePerSm / d.threads);
    d.producerRegs = d.computeRegs / step * step;
  }
  d.computeRegs = d.computeRegs / step * step;
  if (d.realloc && (!target.regs.realloc->contains(d.producerRegs) ||
                    !target.regs.realloc->contains(d.computeRegs)))
    return llvm::createStringError("invalid register allocation: producer=%lld compute=%lld",
                                   (long long)d.producerRegs, (long long)d.computeRegs);
  return d;
}
int64_t RegisterBudget::width(const TargetSpec &t, const Policy &p, int64_t states) const {
  auto available = computeRegs - p.warps.computeReserveRegs;
  if (available <= 0)
    return 0;
  auto raw = std::min(t.mma.n.max, available * threadsPerGroup / (states * t.mma.m));
  return std::bit_floor(uint64_t(raw));
}
