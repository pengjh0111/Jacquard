#pragma once
#include "jq/common/types.cuh"
#include "jq/l0/mbarrier.cuh"
#include "jq/l0/tma.cuh"
#include "jq/l0/tma_ext.cuh"
#include "jq/l1/rows.cuh"
#include "jq/l1/swizzle.cuh"
#include "jq/registry/traits.h"

namespace jq::l2::mem {
template <class T, int N, int PageK> struct TmaRows {
  static constexpr reg::OpTraits kTraits{
      .name = "tma_rows",
      .cls = "mem",
      .header = "jq/l2/mem/tma_rows.cuh",
      .cpp = "jq::l2::mem::TmaRows",
      .requirements = R"({"copy.tma":true})",
      .params =
          R"({"T":["bf16","f16"],"N":{"min":8,"max":256,"step":8},"BK_bytes":[128],"index":["pair"]})",
      .stream = "activations",
      .implements = "warp.fill.act",
      .templ = "T,N,PageK",
      .fill = "tma"};

  // A descriptor covers only the live span. Reading through the end of that
  // span would race the next expert's independently published hidden rows.
  template <class Columns = ColumnMap<>>
  __device__ __forceinline__ static void issue(uint8_t *slot, const CUtensorMap *map, uint64_t *bar,
                                               int row, int col, int len, uint64_t policy = 0,
                                               Columns columns = {}) {
    constexpr int span = swizzleSpanBytes / sizeof(T);
    static_assert(PageK % span == 0);
    const int lane = threadIdx.x % warpSize;
#pragma unroll
    for (int k = 0; k < PageK; k += span) {
      auto *dst = slot + k * N * sizeof(T);
      if (lane == 0) {
        if (policy)
          l0::tma_hint(dst, map, bar, columns(col + k), row, policy);
        else
          l0::tma_load_2d(dst, map, bar, columns(col + k), row);
      }
      constexpr int chunks = swizzleSpanBytes / sizeof(uint4);
      for (int i = len * chunks + lane; i < N * chunks; i += warpSize)
        reinterpret_cast<uint4 *>(dst)[i] = {};
    }
    if (lane == 0)
      l0::mbar_arrive_expect_tx(bar, len * PageK * sizeof(T));
    else
      l0::mbar_arrive(bar);
  }
};
} // namespace jq::l2::mem
