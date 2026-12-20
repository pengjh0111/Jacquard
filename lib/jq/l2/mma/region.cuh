#pragma once
#include "jq/l1/reconfigure.cuh"
#include "jq/l2/mma/fragment.cuh"
#include "jq/l2/xform/epi_swiglu_store.cuh"
#include "jq/l2/xform/token_m.cuh"

namespace jq::l2::mma {

template <int Launch, int Cap, int Barrier, int Threads, class Action>
__device__ __forceinline__ void region(Action action) {
  l1::reconfigure<Launch, Cap, Barrier, Threads>();
  action();
  l1::reconfigure<Cap, Launch, Barrier, Threads>();
}

struct Trial {
  using T = cutlass::bfloat16_t;
  const CUtensorMap *weights;
  const T *x;
  const unsigned *pairs;
  T *output;
  unsigned count, pages, ld, cap;
};

template <int N, int S, bool Token, int Cap, int Launch>
__device__ __forceinline__ void trial(const Trial &p, uint8_t *sm, uint64_t *full,
                                      uint64_t *empty) {
  using T = Trial::T;
  using Shape = Tile<T, N, S, 64, Token>;
  auto job = [&]() {
    typename Shape::template Supply<Input::gather, CsrTokens> source{
        p.weights, p.x, nullptr, {{0, p.pairs, 1}}, 0, 0, p.count, p.ld};
    typename Shape::Math math;
    Pipe<3> pipe{{0, 1, 0}, full, empty, sm, Shape::pageBytes, 0, p.pages};
    pipe.template run<Shape, 1, false>(math, source, 0);
    if constexpr (Token)
      xform::TokenM<T, N>::finish(math.acc[0], p.output, p.ld, Dense{0}, p.count, 0);
    else
      xform::EpiSwiGLUStore<T, 64, N>::finish(math.acc, p.output, p.ld, Dense{0}, p.count, 0);
  };
  region<Launch, Cap, 1, threadsPerGroup>(job);
}
} // namespace jq::l2::mma
