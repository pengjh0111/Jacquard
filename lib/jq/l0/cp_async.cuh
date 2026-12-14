#pragma once
#include "jq/l0/caps.cuh"

#include <cstdint>

namespace jq::l0 {
#ifdef JQ_CAP_CP_ASYNC
__device__ __forceinline__ void cp_async_16_zfill(void *dst, const void *src, uint32_t srcBytes) {
  auto address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :
               : "r"(address), "l"(src), "r"(srcBytes)
               : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int Groups> __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" : : "n"(Groups) : "memory");
}
#endif
} // namespace jq::l0
