#pragma once

#include "jq/common/types.cuh"
#include "jq/l0/wgmma.cuh"
#include "jq/l1/swizzle.cuh"

namespace jq::l2::mma {
template <class T, int BMw, int N> struct MmaChainSS {
  static constexpr int tileK = swizzleSpanBytes / sizeof(T);
  static constexpr int instructionK = 32 / sizeof(T);
  float acc[BMw * N / threadsPerGroup];

  __device__ __forceinline__ void fence_accumulator() {
#pragma unroll
    for (float &element : acc)
      cute::warpgroup_fence_operand(element);
  }

  __device__ __forceinline__ void step(const void *weights, const void *activations, bool first) {
    static_assert(BMw == 64);
    auto a = l0::desc_sw128_kmajor(weights);
    auto b = l0::desc_sw128_kmajor(activations);
    fence_accumulator();
    l0::wgmma_fence();
#pragma unroll
    for (int part = 0; part < tileK / instructionK; ++part) {
      l0::wgmma_ss<T, N>(a, b, acc, !first || part != 0);
      a.bitfield.start_address_ += instructionK * sizeof(T) / copyChunkBytes;
      b.bitfield.start_address_ += instructionK * sizeof(T) / copyChunkBytes;
    }
    l0::wgmma_commit();
    fence_accumulator();
  }
};
} // namespace jq::l2::mma
