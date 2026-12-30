#pragma once
#include "jq/l1/program.cuh"
#include "jq/l2/mem/gather_rows.cuh"
#include "jq/l2/mem/tma_page.cuh"
namespace jq::l2::mem {
template <class C, class Map, int Split> struct Gather {
  template <class X, class Table, class Counts, class Y>
  __device__ __forceinline__ static void run(Context<C> &c, X x, Table, Counts, Y y) {
    GatherRows<BF16, C::rows, 64>::template issue<2>(y.data, x.template ptr<BF16>() + x.col,
                                                     X::stride / sizeof(BF16), CsrTokens{c.pairs()},
                                                     c.len, 0, nullptr);
  }
};
template <class C, class Map, int Split> struct Load {
  template <class X, class Y> __device__ __forceinline__ static void run(Context<C> &c, X x, Y y) {
    constexpr bool weight = X::rows == Rows::range;
    constexpr int height = weight ? C::cols : C::rows;
    if (threadIdx.x % warpSize == 0) {
      int row = weight ? int((X::expert ? c.expert * X::height : 0) + c.col * C::cols) : c.first();
      auto address = uint32_t(__cvta_generic_to_shared(c.full()));
      asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;" ::"r"(address),
                   "n"(height * C::page * sizeof(BF16))
                   : "memory");
      TmaPage<BF16, height, C::page>::issue(y.data, x.map, c.full(), row, x.col);
    }
  }
  template <class X, class Table, class Counts, class Y>
  __device__ __forceinline__ static void run(Context<C> &c, X x, Table, Counts, Y y) {
    run(c, x, y);
  }
};
} // namespace jq::l2::mem
