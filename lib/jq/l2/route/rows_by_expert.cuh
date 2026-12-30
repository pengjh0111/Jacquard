#pragma once
#include "jq/l1/program.cuh"
namespace jq::l2::route {
template <class C, class Map, int Split> struct Count {
  template <class X, class R, class N>
  __device__ __forceinline__ static void run(Context<C> &c, X x, R rows, N counts) {
    for (int j = c.worker; j < C::top; j += c.workers) {
      int pair = c.token * C::top + j;
      int e = x.template ptr<int>()[pair];
      if (unsigned(e) >= C::experts)
        __trap();
      int i = atomicAdd(counts.template ptr<unsigned>() + e, 1u);
      if (i >= C::limit)
        __trap();
      rows.template ptr<unsigned>()[e * C::limit + i] = pair;
    }
  }
};
} // namespace jq::l2::route
