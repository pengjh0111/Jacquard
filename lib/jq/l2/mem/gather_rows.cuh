#pragma once

#include "jq/common/types.cuh"
#include "jq/l0/cp_async.cuh"
#include "jq/l1/swizzle.cuh"
#include "jq/registry/traits.h"

namespace jq::l2::mem {
template <class T, int N, int BK> struct GatherRows {
  static constexpr reg::OpTraits kTraits{
      .name = "gather_rows",
      .cls = "mem",
      .role = "memory",
      .header = "jq/l2/mem/gather_rows.cuh",
      .cpp = "jq::l2::mem::GatherRows",
      .requirements = R"json({"copy.cp_async":true})json",
      .params = R"json({"T":["bf16","f16"],"N":{"min":8,"max":256,"step":8},"BK_bytes":[128]})json",
      .stream = "activations",
      .implements = "jq_warp.fill.act",
      .templ = "T,N,BK",
      .fill = "cp_async"};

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
