#pragma once
#include "jq/common/types.cuh"
#include "jq/l1/swizzle.cuh"
#include "jq/registry/traits.h"

namespace jq::l2::mma {
// A page exposes eight 16-byte chunks of each BF16 row. Each octet owns
// one row at a time. The four warps cover disjoint groups of 16 outputs.
struct WarpDot {
  static constexpr reg::OpTraits kTraits{.name = "warp_dot",
                                         .cls = "mma",
                                         .header = "jq/l2/mma/warp_dot.cuh",
                                         .cpp = "jq::l2::mma::WarpDot",
                                         .requirements = R"({"mma.family":"warpgroup_async"})",
                                         .params = R"({"T":["bf16"],"M":[64],"S":[1],"N":[8]})",
                                         .implements = "warp.single_row",
                                         .templ = "",
                                         .handoff = "mma_drain",
                                         .participantWarps = warpsPerGroup,
                                         .rowsPerWg = 64};
  using T = cutlass::bfloat16_t;
  static constexpr unsigned chunks = swizzleSpanBytes / copyChunkBytes;
  static constexpr unsigned elements = copyChunkBytes / sizeof(T);
  struct alignas(copyChunkBytes) Vector {
    T values[elements];
  };
  template <unsigned Panels>
  __device__ __forceinline__ static void step(float (&sums)[1][4], const uint8_t *weights,
                                              const uint8_t *x) {
    unsigned lane = threadIdx.x % warpSize;
    unsigned chunk = lane % chunks;
    unsigned row = threadIdx.x % threadsPerGroup / chunks;
#pragma unroll
    for (unsigned panel = 0; panel < Panels; ++panel) {
      auto a = *reinterpret_cast<const Vector *>(x + sw128_offset(panel * 8, chunk));
#pragma unroll
      for (unsigned stripe = 0; stripe < 4; ++stripe) {
        unsigned r = 64 * panel + (row / 4) * 16 + stripe * 4 + lane / chunks;
        auto w = *reinterpret_cast<const Vector *>(weights + sw128_offset(r, chunk));
#pragma unroll
        for (unsigned j = 0; j < elements; ++j)
          sums[0][stripe] = fmaf(float(a.values[j]), float(w.values[j]), sums[0][stripe]);
      }
    }
    // All lanes must finish reading shared memory before the elected
    // lane can return this page to a delegated producer.
    __syncwarp();
  }
  __device__ __forceinline__ static void drain(float (&sums)[1][4]) {
    unsigned lane = threadIdx.x % warpSize;
    float rows[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float value = sums[0][i];
#pragma unroll
      for (int step = chunks / 2; step; step /= 2)
        value += __shfl_down_sync(fullWarpMask, value, step, chunks);
      rows[i] = __shfl_sync(fullWarpMask, value, (lane / 4 % 4) * chunks);
    }
    // Preserve the existing epilogue and LastArrival coordinates. Only
    // lane % 4 == 0 owns live token zero for this accumulator shape.
    sums[0][0] = lane < 16 ? rows[0] : rows[1];
    sums[0][2] = lane < 16 ? rows[2] : rows[3];
    sums[0][1] = sums[0][3] = 0.f;
  }
};
} // namespace jq::l2::mma
