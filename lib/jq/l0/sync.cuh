#pragma once

#include "jq/common/types.cuh"

namespace jq::l0 {
__device__ __forceinline__ void named_bar_sync(int id, int threads) {
  asm volatile("bar.sync %0, %1;" : : "r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ uint32_t lanemask_lt() {
  uint32_t result;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(result));
  return result;
}

__device__ __forceinline__ uint32_t match_any(int value) {
  return __match_any_sync(fullWarpMask, value);
}
} // namespace jq::l0
