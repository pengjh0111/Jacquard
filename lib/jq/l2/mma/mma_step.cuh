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
// Block-scaled FP8. The tensor core keeps about 14 mantissa bits, so every page is summed on its
// own, scaled, and added in FP32. A 256-channel slice runs in two halves that share one temporary,
// which keeps a thread at 128 accumulators plus 64 temporaries. After DeepGEMM sm90_fp8_mega_moe
// (MIT).
template <class C, class Map, int Split> struct MultiplyScaled {
  static constexpr int width = 128, parts = C::slice / width, temporaries = width / 2;
  static_assert(C::slice % width == 0);
  struct State {
    float acc[1][C::slice / 2];
    __device__ __forceinline__ void zero() {
#pragma unroll
      for (auto &x : acc[0])
        x = 0;
    }
  };
  template <class X, class W>
  __device__ __forceinline__ static void run(Context<C> &c, X x, W w, State &state) {
    const int first = C::by_rows ? c.group * 64 : 0, slice = C::by_rows ? 0 : c.group * C::slice;
    const float *scales = c.scales();
    const int row = first + c.local / warpSize % warpsPerGroup * 16 + threadIdx.x % warpSize / 4;
    const float x0 = scales[row], x1 = scales[row + 8];
    float w0 = 1, w1 = 1;
    if constexpr (W::scale_cols > 0 && W::scale_cols <= C::page)
      w0 = scales[C::rows], w1 = scales[C::rows + 1];
#pragma unroll
    for (int p = 0; p < parts; ++p) {
      float sum[temporaries];
#pragma unroll
      for (auto &v : sum)
        cute::warpgroup_fence_operand(v);
      l0::wgmma_fence();
      auto a = l0::desc_sw128_kmajor(x.data + first * swizzleSpanBytes);
      auto b = l0::desc_sw128_kmajor(w.data + (slice + p * width) * swizzleSpanBytes);
#pragma unroll
      for (int k = 0; k < swizzleSpanBytes / 32; ++k) {
        l0::wgmma_ss<E4M3, width>(a, b, sum, k);
        a.bitfield.start_address_ += 32 / copyChunkBytes;
        b.bitfield.start_address_ += 32 / copyChunkBytes;
      }
      l0::wgmma_commit();
#pragma unroll
      for (auto &v : sum)
        cute::warpgroup_fence_operand(v);
      l0::wgmma_wait<0>();
#pragma unroll
      for (int i = 0; i < temporaries / 4; ++i) {
        // Halves of a packed matrix alternate every 8 channels, plain blocks change every page.
        const bool second = W::pack ? i & 1 : (slice + p * width) / C::page;
        const float scale = second ? w1 : w0;
        float *acc = state.acc[0] + p * temporaries + i * 4;
        acc[0] += x0 * scale * sum[i * 4];
        acc[1] += x0 * scale * sum[i * 4 + 1];
        acc[2] += x1 * scale * sum[i * 4 + 2];
        acc[3] += x1 * scale * sum[i * 4 + 3];
      }
    }
  }
};
} // namespace jq::l2::mma
