#pragma once
#include "jq/common/types.cuh"
#include "jq/l0/regs.cuh"

namespace jq::l1 {
// Participating warpgroups can reach this rendezvous from different
// instructions. Use the unaligned PTX form with a whole-warp count.
template <int Id, int Participants> __device__ __forceinline__ void modeBarrier() {
  static_assert(Participants > 0 && Participants % threadsPerGroup == 0);
  asm volatile("barrier.sync %0, %1;" : : "n"(Id), "n"(Participants) : "memory");
}

// Call after draining accumulators. Keep each register region statically
// bounded so ptxas sees the allocation on every path to its MMA operations.
template <int From, int To, int Id, int Participants>
__device__ __forceinline__ void reconfigure() {
  if constexpr (From > To)
    l0::regs_dec<To>();
  modeBarrier<Id, Participants>();
  if constexpr (From < To)
    l0::regs_inc<To>();
  modeBarrier<Id, Participants>();
}
} // namespace jq::l1
