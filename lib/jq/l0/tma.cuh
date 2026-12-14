#pragma once
#include "jq/l0/caps.cuh"

#include <cstdint>
#include <cuda.h>

namespace jq::l0 {
#ifdef JQ_CAP_TMA
__device__ __forceinline__ void tma_load_2d(void *dst, const CUtensorMap *map, uint64_t *barrier,
                                            int c0, int c1) {
  auto d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  auto b = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%3, %4}], [%2];"
               :
               : "r"(d), "l"(map), "r"(b), "r"(c0), "r"(c1)
               : "memory");
}
#endif
} // namespace jq::l0
