#pragma once
#include <cstdint>
namespace jq::l2::route {
template <int Experts> struct RowsByExpert {
  __device__ __forceinline__ static void run(const int32_t *ids, int pairs, uint32_t *rows,
                                             uint32_t *counts, int worker, int workers) {
    for (int i = blockIdx.x * workers + worker; i < pairs; i += gridDim.x * workers) {
      int expert = ids[i];
      if (unsigned(expert) >= Experts)
        __trap();
      int pos = atomicAdd(counts + expert, 1u);
      rows[expert * pairs + pos] = i;
    }
  }
};
} // namespace jq::l2::route
