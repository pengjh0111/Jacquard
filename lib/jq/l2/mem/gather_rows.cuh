#pragma once

#include "jq/common/types.cuh"
#include "jq/l0/cp_async.cuh"
#include "jq/l1/swizzle.cuh"

namespace jq::l2::mem {
template <class T, int N, int BK> struct GatherRows {
  template <class Rows>
  __device__ __forceinline__ static void issue(uint8_t *slot, const T *base, int ld, Rows rows,
                                               int len, int kb) {
    static_assert(BK * sizeof(T) == swizzleSpanBytes);
    constexpr int chunks = BK * sizeof(T) / copyChunkBytes;
    int lane = threadIdx.x % warpSize;
    for (int flat = lane; flat < N * chunks; flat += warpSize) {
      int n = flat / chunks;
      int chunk = flat % chunks;
      bool valid = n < len;
      const T *src = base;
      if (valid)
        src +=
            static_cast<int64_t>(rows.row(n)) * ld + kb * BK + chunk * copyChunkBytes / sizeof(T);
      l0::cp_async_16_zfill(slot + sw128_offset(n, chunk), src, valid ? copyChunkBytes : 0);
    }
  }
};
} // namespace jq::l2::mem
