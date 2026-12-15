#pragma once
#include "jq/l0/caps.cuh"
#include <cstdint>
namespace jq::l0 {
#ifdef JQ_CAP_CACHE_HINT
__device__ __forceinline__ uint64_t evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0,1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0,1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t priority(int hint) {
  return hint == 1 ? evict_first() : hint == 2 ? evict_last() : 0;
}
#endif
} // namespace jq::l0
