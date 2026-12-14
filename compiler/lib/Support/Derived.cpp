#include "jq/Support/Derived.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <bit>

using namespace jq;

llvm::Expected<Derived> Derived::compute(const LayerShape &layer, const TargetSpec &target,
                                         const DeviceInfo &device, const Policy &policy) {
  Derived d{};
  if (!layer.dtype.isBF16() && !layer.dtype.isF16())
    return llvm::createStringError("jq-graph-to-tile: expected bf16 or f16 element type");
  d.elementBytes = layer.dtype.getIntOrFloatBitWidth() / 8;
  if (policy.tile.bkBytes % d.elementBytes != 0)
    return llvm::createStringError(
        "jq-graph-to-tile: tile.bk_bytes=%lld is not aligned to %lld bytes",
        (long long)policy.tile.bkBytes, (long long)d.elementBytes);
  d.bk = policy.tile.bkBytes / d.elementBytes;
  d.bm = policy.tile.bm;
  d.bmw = d.bm / policy.warps.computeWgs;
  for (auto [name, dimension] :
       {std::pair{"hidden", layer.hidden}, std::pair{"intermediate", layer.intermediate},
        std::pair{"shared.intermediate", layer.sharedIntermediate.value_or(d.bk)}}) {
    if (dimension % d.bk != 0)
      return llvm::createStringError("jq-graph-to-tile: %s=%lld must be divisible by BK=%lld", name,
                                     (long long)dimension, (long long)d.bk);
  }
  d.kbH = layer.hidden / d.bk;
  d.kbI = layer.intermediate / d.bk;
  d.kbIs = layer.sharedIntermediate.value_or(0) / d.bk;
  d.r = llvm::divideCeil(layer.experts, d.bm);
  d.s = llvm::divideCeil(d.kbH, policy.router.kblocksPerTask);
  d.g13 = 2 * layer.intermediate / d.bm;
  d.g2 = llvm::divideCeil(layer.hidden, d.bm);
  d.g13s = 2 * layer.sharedIntermediate.value_or(0) / d.bm;
  auto regs = RegisterBudget::get(target, policy);
  if (!regs)
    return regs.takeError();
  d.threads = regs->threads;
  d.grid = device.numSms;
  d.producerRegs = regs->producerRegs;
  d.computeRegs = regs->computeRegs;
  d.realloc = regs->realloc;
  if (d.bmw <= 0 || d.computeRegs <= policy.warps.computeReserveRegs)
    return llvm::createStringError(
        "jq-graph-to-tile: no accumulator budget with compute_regs=%lld, "
        "reserve=%lld, BMw=%lld",
        (long long)d.computeRegs, (long long)policy.warps.computeReserveRegs, (long long)d.bmw);
  int64_t n = (d.computeRegs - policy.warps.computeReserveRegs) * threadsPerGroup / d.bmw;
  n = std::min(n, target.mma.n.max);
  d.nReg = n / target.mma.n.step * target.mma.n.step;
  auto limit = std::min(policy.tokens.chainMax, d.nReg);
  for (int64_t size : policy.tokens.templates) {
    if (size > limit)
      break;
    if (!target.mma.n.contains(size))
      return llvm::createStringError("jq-graph-to-tile: tokens.templates entry %lld is outside "
                                     "target mma.n [%lld, %lld] step %lld",
                                     (long long)size, (long long)target.mma.n.min,
                                     (long long)target.mma.n.max, (long long)target.mma.n.step);
    d.templates.push_back(size);
  }
  if (d.templates.empty())
    return llvm::createStringError(
        "jq-graph-to-tile: no tokens.templates entry <= min(chain_max=%lld, N_reg=%lld)",
        (long long)policy.tokens.chainMax, (long long)d.nReg);
  d.nMax = d.templates.back();
  if (layer.buckets.empty())
    return llvm::createStringError("jq-graph-to-tile: jq.buckets is empty");
  d.bMax = layer.buckets.back();
  return d;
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
    d.computeRegs =
        std::min(realloc.max, (target.regs.filePerSm / threadsPerGroup - d.producerRegs) /
                                  policy.warps.computeWgs);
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
