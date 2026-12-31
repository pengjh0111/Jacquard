#pragma once
#include "jq/l0/mbarrier.cuh"
#include "jq/l1/program.cuh"
#include "jq/l2/mem/gather_rows.cuh"
#include "jq/l2/mem/tma_page.cuh"
#include <type_traits>
namespace jq::l2::mem {
template <class X> using Element = std::conditional_t<X::bits == 8, uint8_t, BF16>;

// Encoded rows carry one scale per page behind the data.
template <class C, class X, class Row>
__device__ __forceinline__ void row_scales(Context<C> &c, X x, Row rows) {
  if constexpr (X::scale_cols > 0) {
#pragma unroll
    for (int n = threadIdx.x % warpSize; n < C::rows; n += warpSize)
      if (n < c.len)
        l0::cp_async_4(c.scales() + n, x.data + int64_t(rows.row(n)) * X::stride + X::columns +
                                           x.col / X::scale_cols * sizeof(float));
  }
}
// Two weight scales cover a tile page: both halves of a packed matrix or two blocks of a plain one.
// A scale that spans the whole row belongs to finish.
template <class C, class X> __device__ __forceinline__ void block_scales(Context<C> &c, X x) {
  if constexpr (X::scale_cols > 0 && X::scale_cols <= C::page) {
    constexpr int blocks = X::height / X::scale_rows, pages = X::columns / X::scale_cols;
    constexpr int count = X::pack ? 2 : C::cols / X::scale_rows;
    static_assert(count == 1 || count == 2);
    int lane = threadIdx.x % warpSize;
    if (lane < count) {
      int block = X::pack ? c.col * C::cols / (2 * X::scale_rows) + lane * blocks / 2
                          : c.col * C::cols / X::scale_rows + lane;
      block += X::expert ? c.expert * blocks : 0;
      l0::cp_async_4(c.scales() + C::rows + lane,
                     reinterpret_cast<const float *>(x.scale) + block * pages + x.col / C::page);
    }
  }
}
template <class C, class Map, int Split> struct Gather {
  template <class X, class Table, class Counts, class Y>
  __device__ __forceinline__ static void run(Context<C> &c, X x, Table, Counts, Y y) {
    using T = Element<X>;
    constexpr int span = swizzleSpanBytes / sizeof(T);
    CsrTokens rows{c.pairs()};
    GatherRows<T, C::rows, span>::template issue<C::page / span>(
        y.data, x.template ptr<T>() + x.col, X::stride / sizeof(T), rows, c.len, 0, nullptr);
    row_scales(c, x, rows);
  }
};
template <class C, class Map, int Split> struct Load {
  template <class X, class Y> __device__ __forceinline__ static void run(Context<C> &c, X x, Y y) {
    using T = Element<X>;
    constexpr bool weight = X::rows == Rows::range;
    constexpr int height = weight ? C::cols : C::rows;
    if (threadIdx.x % warpSize == 0) {
      int row = weight ? int((X::expert ? c.expert * X::height : 0) + c.col * C::cols) : c.first();
      l0::mbar_expect_tx(c.full(), height * C::page * sizeof(T));
      TmaPage<T, height, C::page>::issue(y.data, x.map, c.full(), row, x.col);
    }
    if constexpr (weight)
      block_scales(c, x);
    else
      row_scales(c, x, Dense{c.first()});
  }
  template <class X, class Table, class Counts, class Y>
  __device__ __forceinline__ static void run(Context<C> &c, X x, Table, Counts, Y y) {
    run(c, x, y);
  }
};
} // namespace jq::l2::mem
