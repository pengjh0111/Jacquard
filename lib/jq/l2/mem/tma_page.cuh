#pragma once
#include "jq/l0/tma.cuh"
#include "jq/l0/tma_ext.cuh"
#include "jq/l1/swizzle.cuh"
#include "jq/registry/traits.h"

namespace jq::l2::mem {
template <class T, int Rows, int PageK> struct TmaPage {
  static constexpr reg::OpTraits kTraits{
      .name = "tma_page",
      .cls = "mem",
      .role = "weight",
      .header = "jq/l2/mem/tma_page.cuh",
      .cpp = "jq::l2::mem::TmaPage",
      .requirements = R"({"copy.tma":true})",
      .params = R"({"T":["bf16","f16"],"Rows":[64,128],"PageK":[64,128,256]})",
      .implements = "jq_warp.fill.weight",
      .templ = "T,Rows,PageK",
      .fill = "tma"};
  static constexpr int span = swizzleSpanBytes / sizeof(T);
  static_assert(PageK % span == 0);
  template <int BoxRows = Rows>
  __device__ __forceinline__ static void issue(void *slot, const CUtensorMap *map, uint64_t *bar,
                                               int row, int col, uint64_t policy = 0) {
#pragma unroll
    for (int offset = 0; offset < PageK; offset += span) {
      static_assert(Rows % BoxRows == 0);
#pragma unroll
      for (int r = 0; r < Rows; r += BoxRows) {
        void *panel = static_cast<T *>(slot) + offset * Rows + r * span;
        if (policy)
          l0::tma_hint(panel, map, bar, col + offset, row + r, policy);
        else
          l0::tma_load_2d(panel, map, bar, col + offset, row + r);
      }
    }
  }
};
} // namespace jq::l2::mem
