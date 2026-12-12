#pragma once

#include "jq/common/debug.cuh"
#include "jq/l0/atomic.cuh"
#include "jq/l0/fence.cuh"

namespace jq {
struct Events {
  uint32_t *base;
#ifdef JQ_KERNEL_DEBUG
  DebugState *debug = nullptr;
#endif
#ifdef JQ_KERNEL_TRACE
  uint32_t *waitCycles = nullptr;
#endif

  __device__ __forceinline__ void wait(uint32_t index, uint32_t target) const {
#ifdef JQ_KERNEL_TRACE
    auto start = clock64();
#endif
    unsigned delay = 32;
#ifdef JQ_KERNEL_DEBUG
    uint64_t begin = l0::globaltimer_ns();
#endif
    uint32_t observed;
    while ((observed = l0::ld_acquire_gpu(base + index)) < target) {
#ifdef JQ_KERNEL_DEBUG
      if (debug) {
        auto now = l0::globaltimer_ns();
        if (now - begin > debug->timeoutNs)
          debug->fail(FailureKind::event, index, target, observed, now);
      }
#endif
      __nanosleep(delay);
      delay = delay < 256 ? delay * 2 : delay;
    }
#ifdef JQ_KERNEL_TRACE
    *waitCycles += clock64() - start;
#endif
  }

  __device__ __forceinline__ void notify(uint32_t index, uint32_t count = 1) const {
    l0::fence_acq_rel_gpu();
    l0::red_add_relaxed_gpu(base + index, count);
  }

  __device__ __forceinline__ void resetLastCTA(uint32_t doneIndex, uint32_t grid) const {
    __shared__ bool last;
    __syncthreads();
    if (threadIdx.x == 0)
      last = l0::atom_add_acq_rel_gpu(base + doneIndex, 1) == grid - 1;
    __syncthreads();
    if (last)
      for (uint32_t index = threadIdx.x; index <= doneIndex; index += blockDim.x)
        base[index] = 0;
  }
};
} // namespace jq
