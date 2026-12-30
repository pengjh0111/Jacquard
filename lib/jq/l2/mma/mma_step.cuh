#pragma once
#include "jq/l0/wgmma.cuh"
#include "jq/l1/program.cuh"
#include "jq/l1/swizzle.cuh"

namespace jq::l2::mma {
template <class T, int M, int S, int N> struct MmaStep {
  static_assert(M == 64 && (S == 1 || S == 2));

  static constexpr int elements = M * N / threadsPerGroup;
  float acc[S][elements];

  __device__ __forceinline__ void zero() {
#pragma unroll
    for (int i = 0; i < S; ++i) {
#pragma unroll
      for (auto &x : acc[i])
        x = 0;
    }
  }

  __device__ __forceinline__ void fence() {
#pragma unroll
    for (int i = 0; i < S; ++i) {
#pragma unroll
      for (auto &x : acc[i])
        cute::warpgroup_fence_operand(x);
    }
  }

  // All panels and states of one page form a single FIFO retirement unit.
  template <int Panels = 1, int StrideA = M * S, int StrideB = N>
  __device__ __forceinline__ void step(const void *activation, const void *weight) {
    fence();
    l0::wgmma_fence();
#pragma unroll
    for (int part = 0; part < Panels; ++part) {
#pragma unroll
      for (int i = 0; i < S; ++i) {
        auto a = l0::desc_sw128_kmajor(static_cast<const uint8_t *>(activation) +
                                       (part * StrideA + i * M) * swizzleSpanBytes);
        auto b = l0::desc_sw128_kmajor(static_cast<const uint8_t *>(weight) +
                                       part * StrideB * swizzleSpanBytes);
#pragma unroll
        for (int k = 0; k < swizzleSpanBytes / 32; ++k) {
          l0::wgmma_ss<T, N>(a, b, acc[i], true);
          a.bitfield.start_address_ += 32 / copyChunkBytes;
          b.bitfield.start_address_ += 32 / copyChunkBytes;
        }
      }
    }
    l0::wgmma_commit();
    fence();
  }
};
template <class C, class Map, int Split> struct Multiply {
  using State = MmaStep<BF16, 64, 1, C::slice>;
  template <class X, class W>
  __device__ __forceinline__ static void run(Context<C> &c, X x, W w, State &state) {
    state.template step<2, C::rows, C::cols>(x.data + (C::by_rows ? c.group * 64 * 128 : 0),
                                             w.data + (C::by_rows ? 0 : c.group * C::slice * 128));
    l0::wgmma_wait<0>();
    state.fence();
  }
};
} // namespace jq::l2::mma
