#pragma once

#include "jq/common/debug.cuh"
#include "jq/l0/atomic.cuh"
#include "jq/l0/fence.cuh"

#include "jq/registry/traits.h"
namespace jq::l1 {
struct Counters {
  static constexpr reg::OpTraits kTraits{.name = "counters",
                                         .cls = "sync",
                                         .role = "compute",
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

  // All CTAs have observed completion before the final CTA reclaims the
  // counters. Epoch zero denotes never-used storage. Clear stale lease
  // words only at wrap to avoid aliasing an inactive lease after 2^32 calls.
  __device__ __forceinline__ void resetLastCTA(uint32_t doneIndex, uint32_t grid,
                                               uint32_t *generation = nullptr,
                                               uint64_t *leases = nullptr,
                                               uint32_t capacity = 0) const {
    bool last = false;
    __syncthreads();
    if (threadIdx.x == 0)
      last = arrive_last(doneIndex, 1, grid);
    if (__syncthreads_or(last)) {
      if (generation) {
        uint32_t epoch = *generation;
        __syncthreads();
        if (epoch == UINT32_MAX)
          for (uint32_t i = threadIdx.x; i < capacity; i += blockDim.x)
            leases[i] = 0;
        __syncthreads();
        if (!threadIdx.x)
          *generation = epoch == UINT32_MAX ? 1 : (epoch ? epoch : 1) + 1;
      }
      for (uint32_t index = threadIdx.x; index <= doneIndex; index += blockDim.x)
        base[index] = 0;
    }
  }
};
} // namespace jq::l1
