#pragma once
#include "jq/l1/program.cuh"
namespace jq::l2::route {
template <class C, class Map, int Split> struct Combine {
  template <class X, class W, class Ids, class Y>
  __device__ __forceinline__ static void run(Context<C> &c, X x, W weights, Ids, Y y) {
    sum(c, x, weights, nullptr, y);
  }
  template <class X, class W, class Ids, class Shared, class Y>
  __device__ __forceinline__ static void run(Context<C> &c, X x, W weights, Ids, Shared shared,
                                             Y y) {
    sum(c, x, weights, shared.template ptr<BF16>(), y);
  }
  template <class X, class W, class Y>
  __device__ __forceinline__ static void sum(Context<C> &c, X x, W weights, const BF16 *shared,
                                             Y y) {
    for (int col = c.worker; col < Y::columns; col += c.workers) {
      int i = c.token * Y::columns + col;
      float acc = shared ? float(shared[i]) : 0;
#pragma unroll 1
      for (int j = 0; j < C::top; j++) {
        int p = c.token * C::top + j;
        acc += weights.template ptr<float>()[p] *
               float(x.template ptr<BF16>()[int64_t(p) * X::columns + col]);
      }
      y.template ptr<BF16>()[i] = BF16(acc);
    }
  }
};
} // namespace jq::l2::route
