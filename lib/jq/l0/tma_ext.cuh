#pragma once
#include <cstdint>
#include <cuda.h>
namespace jq::l0 {
#if !defined(__CUDA_ARCH__) || defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void tma_multicast(void *dst, const CUtensorMap *map, uint64_t *bar,
                                              int x, int y, uint16_t mask) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::"
      "cluster [%0],[%1,{%3,%4}],[%2],%5;" ::"r"(unsigned(__cvta_generic_to_shared(dst))),
      "l"(map), "r"(unsigned(__cvta_generic_to_shared(bar))), "r"(x), "r"(y), "h"(mask)
      : "memory");
}
#endif
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
__device__ __forceinline__ void tma_hint(void *dst, const CUtensorMap *map, uint64_t *bar, int x,
                                         int y, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0],[%1,{%3,%4}],[%2],%5;" ::"r"(unsigned(__cvta_generic_to_shared(dst))),
      "l"(map), "r"(unsigned(__cvta_generic_to_shared(bar))), "r"(x), "r"(y), "l"(policy)
      : "memory");
}
#endif
} // namespace jq::l0
