#pragma once

#include "jq/l1/rows.cuh"
#include "jq/l2/xform/epi_store_f32.cuh"
#include "jq/registry/traits.h"
#include <cmath>

namespace jq::l2::xform {
template <class T, int BMw, int N> struct EpiSwiGLUStore {
  static constexpr reg::OpTraits kTraits{
      .name = "epi_swiglu_store",
      .cls = "xform",
      .header = "jq/l2/xform/epi_swiglu_store.cuh",
      .cpp = "jq::l2::xform::EpiSwiGLUStore",
      .requirements = R"json({"mma.family":"warpgroup_async"})json",
      .params = R"json({"T":["bf16","f16"],"N":{"min":8,"max":256,"step":8}})json",
      .implements = "warp.finish.swiglu",
      .templ = "T,BMw,N"};

  template <int S, class Rows, class Columns = ColumnMap<>>
  __device__ __forceinline__ static void finish(const float (&acc)[S][BMw * N / threadsPerGroup],
                                                T *dst, int ld, Rows rows, int len, int tile,
                                                Columns columns = {}) {
#pragma unroll
    for (int i = 0; i < S; ++i)
      run(acc[i], i, dst, ld, rows, len, tile * S * (BMw / 2), columns);
  }
  template <class Rows, class Columns = ColumnMap<>>
  __device__ __forceinline__ static void run(const float (&acc)[BMw * N / threadsPerGroup], int wg,
                                             T *dst, int ld, Rows rows, int len, int col0,
                                             Columns columns = {}) {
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
          dst[static_cast<int64_t>(rows.row(token)) * ld + columns(row)] =
              T(gate / (1.0f + expf(-gate)) * up);
        }
      }
    }
  }
};
} // namespace jq::l2::xform
