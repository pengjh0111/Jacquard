#pragma once

#include "jq/l0/atomic.cuh"
#include "jq/l0/fence.cuh"

#include "jq/registry/traits.h"
namespace jq::l1 {
struct Counters {
  static constexpr reg::OpTraits kTraits{.name = "counters",
                                         .cls = "sync",
                                         .header = "jq/l1/counters.cuh",
                                         .cpp = "jq::l1::Counters",
                                         .implements = "warp.counter",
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
};
} // namespace jq::l1
