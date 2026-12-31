#pragma once
#include "jq/l1/program.cuh"
namespace jq::l2::route {
// Every pair goes straight into the row table of the rank that holds its expert.
template <class C, class Map, int Split> struct Count {
  template <class X, class R, class N>
  __device__ __forceinline__ static void run(Context<C> &c, X x, R, N tally) {
    for (int j = c.worker; j < C::top; j += c.workers) {
      const int pair = c.token * C::top + j, e = x.template ptr<int>()[pair];
      if (unsigned(e) >= C::experts)
        __trap();
      const int i = atomicAdd(tally.template ptr<unsigned>() + e, 1u);
      if (i >= C::limit)
        __trap();
      c.table(c.windows[C::owners(e)], C::indices(e), c.rank)[i] = pair;
    }
  }
};
// One expert per iteration. Its owner learns how many rows this rank sends.
template <class C, class Map, int Split> struct Publish {
  template <class X, class Y> __device__ __forceinline__ static void run(Context<C> &c, X x, Y) {
    if (!c.worker)
      reinterpret_cast<uint32_t *>(c.windows[C::owners(c.token)] +
                                   C::counts)[C::indices(c.token) * C::ranks + c.rank] =
          x.template ptr<uint32_t>()[c.token];
  }
};
} // namespace jq::l2::route
