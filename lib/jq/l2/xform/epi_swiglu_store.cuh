#pragma once

#include "jq/l2/xform/epi_store_f32.cuh"
#include <cmath>

namespace jq::l2::xform {
template <class T, int BMw, int N> struct EpiSwiGLUStore {
  template <class Rows>
  __device__ __forceinline__ static void run(const float (&acc)[BMw * N / threadsPerGroup], int wg,
                                             T *dst, int ld, Rows rows, int len, int col0) {
    auto lane = AccumulatorLane::get();
    int row = col0 + wg * BMw / 2 + lane.row - lane.row / 16 * 8;
#pragma unroll
    for (int frag = 0; frag < N / AccumulatorLane::tokenStride; ++frag) {
#pragma unroll
      for (int tokenInPair = 0; tokenInPair < 2; ++tokenInPair) {
        int token = frag * AccumulatorLane::tokenStride + lane.token + tokenInPair;
        if (token < len) {
          int offset = frag * AccumulatorLane::valuesPerFragment + tokenInPair;
          float gate = acc[offset];
          float up = acc[offset + 2];
          dst[static_cast<int64_t>(rows.row(token)) * ld + row] =
              T(gate / (1.0f + expf(-gate)) * up);
        }
      }
    }
  }
};
} // namespace jq::l2::xform
