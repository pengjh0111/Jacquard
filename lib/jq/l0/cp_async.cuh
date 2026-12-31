#pragma once
#include "jq/l0/caps.cuh"

#include <cstdint>

namespace jq::l0 {
#ifdef JQ_CAP_CP_ASYNC
__device__ __forceinline__ void cp_async_16_zfill(void *dst, const void *src, uint32_t srcBytes,
                                                  uint64_t policy = 0) {
  auto address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  if (policy)
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
                 :
                 : "r"(address), "l"(src), "r"(srcBytes), "l"(policy)
                 : "memory");
  else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :
                 : "r"(address), "l"(src), "r"(srcBytes)
                 : "memory");
}

__device__ __forceinline__ void cp_async_4(void *dst, const void *src) {
  auto address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" : : "r"(address), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async_arrive(uint64_t *barrier) {
  auto address = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" : : "r"(address) : "memory");
}
#endif
} // namespace jq::l0
