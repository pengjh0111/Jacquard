#pragma once

#include "jq/common/types.cuh"
#include "jq/registry/traits.h"

namespace jq::l2::xform {
// One lane owns two tokens and the corresponding row pair in an 8-column fragment.
struct AccumulatorLane {
  int row, token;
  static constexpr int rowPairStride = 8;
  static constexpr int tokenStride = 8;
  static constexpr int valuesPerFragment = 4;

  __device__ __forceinline__ static AccumulatorLane get() {
    int lane = threadIdx.x % warpSize;
    int warp = threadIdx.x / warpSize % warpsPerGroup;
    return {16 * warp + lane / 4, 2 * (lane % 4)};
  }
};

template <int BMw, int N> struct EpiStoreF32 {
  static constexpr reg::OpTraits kTraits{.name = "epi_store_f32",
                                         .cls = "xform",
                                         .role = "compute",
                                         .header = "jq/l2/xform/epi_store_f32.cuh",
                                         .cpp = "jq::l2::xform::EpiStoreF32",
                                         .requirements =
                                             R"json({"mma.family":"warpgroup_async"})json",
                                         .params = R"json({"N":{"min":8,"max":256,"step":8}})json",
                                         .implements = "jq_tile.epilogue identity",
                                         .templ = "BMw,N"};

  template <class Rows>
  __device__ __forceinline__ static void run(const float (&acc)[BMw * N / threadsPerGroup], int wg,
                                             float *dst, int ld, Rows rows, int len, int col0,
                                             int mValid) {
    auto lane = AccumulatorLane::get();
    int row = col0 + wg * BMw + lane.row;
#pragma unroll
    for (int frag = 0; frag < N / AccumulatorLane::tokenStride; ++frag) {
#pragma unroll
      for (int tokenInPair = 0; tokenInPair < 2; ++tokenInPair) {
        int token = frag * AccumulatorLane::tokenStride + lane.token + tokenInPair;
        if (token < len) {
          auto index = static_cast<int64_t>(rows.row(token)) * ld + row;
          int offset = frag * AccumulatorLane::valuesPerFragment + tokenInPair;
          if (row < mValid)
            dst[index] = acc[offset];
          if (row + AccumulatorLane::rowPairStride < mValid)
            dst[index + AccumulatorLane::rowPairStride] = acc[offset + 2];
        }
      }
    }
  }
};
} // namespace jq::l2::xform
