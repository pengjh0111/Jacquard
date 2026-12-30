#pragma once
#include "jq/l0/mbarrier.cuh"

namespace jq::l1 {
template <int Stages> struct Ring {
  uint64_t full[Stages], empty[Stages];
  __device__ __forceinline__ void init(int writers, int readers) {
    for (int i = 0; i < Stages; ++i) {
      l0::mbar_init(full + i, writers);
      l0::mbar_init(empty + i, readers);
    }
    l0::fence_mbar_init();
  }
  __device__ __forceinline__ uint64_t *reserve(unsigned seq) {
    if (seq >= Stages)
      l0::mbar_wait_parity(empty + seq % Stages, ((seq / Stages) - 1) & 1);
    return full + seq % Stages;
  }
  __device__ __forceinline__ void wait(unsigned seq) {
    l0::mbar_wait_parity(full + seq % Stages, (seq / Stages) & 1);
  }
  __device__ __forceinline__ void release(unsigned seq) { l0::mbar_arrive(empty + seq % Stages); }
};
} // namespace jq::l1
