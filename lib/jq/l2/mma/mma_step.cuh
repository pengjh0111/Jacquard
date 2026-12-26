#pragma once
#include "jq/common/types.cuh"
#include "jq/l0/wgmma.cuh"
#include "jq/l1/swizzle.cuh"
#include "jq/registry/traits.h"

namespace jq::l2::mma {
template <class T, int M, int S, int N> struct MmaStep {
  static_assert(M == 64 && (S == 1 || S == 2));
  static constexpr reg::OpTraits kTraits{
      .name = "mma_step",
      .cls = "mma",
      .header = "jq/l2/mma/mma_step.cuh",
      .cpp = "jq::l2::mma::MmaStep",
      .requirements = R"({"mma.family":"warpgroup_async"})",
      .params = R"({"T":["bf16","f16"],"M":[64],"S":[1,2],"N":{"min":8,"max":256,"step":8}})",
      .implements = "warp.step",
      .templ = "T,M,S,N",
      .handoff = "mma_drain",
      .participantWarps = warpsPerGroup,
      .rowsPerWg = M};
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
  template <int Panels = 1, int StrideM = M * S, int StrideN = N>
  __device__ __forceinline__ void step(const void *weightPage, const void *actPage) {
    fence();
    l0::wgmma_fence();
#pragma unroll
    for (int part = 0; part < Panels; ++part) {
#pragma unroll
      for (int i = 0; i < S; ++i) {
        auto a = l0::desc_sw128_kmajor(static_cast<const uint8_t *>(weightPage) +
                                       (part * StrideM + i * M) * swizzleSpanBytes);
        auto b = l0::desc_sw128_kmajor(static_cast<const uint8_t *>(actPage) +
                                       part * StrideN * swizzleSpanBytes);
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
} // namespace jq::l2::mma
