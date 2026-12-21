#pragma once

#include "jq/common/debug.cuh"
#include "jq/l0/atomic.cuh"
#include "jq/l0/fence.cuh"

#include "jq/registry/traits.h"
namespace jq::l1 {
struct Counters {
  static constexpr reg::OpTraits kTraits{.name = "counters",
                                         .cls = "sync",
                                         .header = "jq/l1/counters.cuh",
                                         .cpp = "jq::l1::Counters",
                                         .implements = "jq_warp.counter",
                                         .templ = ""};

  uint32_t *base;
  __device__ __forceinline__ bool ready(uint32_t index, uint32_t target) const {
    return l0::ld_acquire_gpu(base + index) >= target;
  }

  __device__ __forceinline__ void notify(uint32_t index, uint32_t count = 1) const {
    l0::fence_acq_rel_gpu();
    l0::red_add_relaxed_gpu(base + index, count);
  }

  __device__ __forceinline__ bool arrive_last(uint32_t index, uint32_t count,
                                              uint32_t target) const {
    return l0::atom_add_acq_rel_gpu(base + index, count) + count == target;
  }

  // The selector is independent of the lease epoch, which skips zero.
  // All CTAs read the selector after the predecessor wait and before
  // arriving at departure. Only the last arrival can advance it.
  __device__ static Counters active(uint32_t *storage, uint32_t done, const uint32_t *generation) {
    return {storage + generation[1] * (done + 1)};
  }
  __device__ __forceinline__ void depart(uint32_t done, uint32_t *generation, uint64_t *leases,
                                         uint32_t capacity) const {
    auto *next = generation[1] ? base - (done + 1) : base + (done + 1);
    unsigned epoch = *generation;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i <= done; i += gridDim.x * blockDim.x)
      next[i] = 0;
    __syncthreads();
    bool last = !threadIdx.x && arrive_last(done, 1, gridDim.x);
    if (__syncthreads_or(last)) {
      if (epoch == UINT32_MAX) {
        for (uint32_t i = threadIdx.x; i < capacity; i += blockDim.x)
          leases[i] = 0;
        __syncthreads();
      }
      if (!threadIdx.x) {
        generation[1] ^= 1;
        *generation = epoch == UINT32_MAX ? 1 : (epoch ? epoch : 1) + 1;
      }
    }
  }
};
} // namespace jq::l1
