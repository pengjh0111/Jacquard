#pragma once
#include "jq/l1/rows.cuh"
#include "jq/l2/xform/epi_store_f32.cuh"

namespace jq::l2::xform {
// In the transposed problem each lane owns two adjacent columns
// from every eight-column slice and the same two token positions.
template <class T, int N> struct TokenM {
  static_assert(N % 16 == 0);
  template <class Rows, class Columns = ColumnMap<>>
  __device__ __forceinline__ static void finish(const float (&acc)[N / 2], T *out, int ld,
                                                Rows rows, unsigned len, unsigned tile,
                                                Columns columns = {}) {
    auto lane = AccumulatorLane::get();
#pragma unroll
    for (unsigned r = 0; r < 2; ++r) {
      unsigned t = lane.row + 8 * r;
      if (t < len) {
        auto *dst = out + int64_t(rows.row(t)) * ld;
#pragma unroll
        for (unsigned f = 0; f < N / 16; ++f)
#pragma unroll
          for (unsigned j = 0; j < 2; ++j) {
            unsigned index = f * 8 + r * 2 + j;
            float gate = acc[index];
            dst[columns(tile * (N / 2) + lane.token + f * 8 + j)] =
                T(gate / (1.f + expf(-gate)) * acc[index + 4]);
          }
      }
    }
  }
  template <class Rows>
  __device__ __forceinline__ static void store(const float (&acc)[N / 2], T *out, int ld, Rows rows,
                                               unsigned len, unsigned tile, const float *weights) {
    auto lane = AccumulatorLane::get();
#pragma unroll
    for (unsigned r = 0; r < 2; ++r) {
      unsigned t = lane.row + 8 * r;
      if (t < len) {
        auto pair = rows.row(t);
        auto *dst = out + int64_t(pair) * ld + tile * N + lane.token;
        float weight = weights ? weights[pair] : 1.f;
#pragma unroll
        for (unsigned f = 0; f < N / 8; ++f)
#pragma unroll
          for (unsigned j = 0; j < 2; ++j)
            dst[f * 8 + j] = T(weight * acc[f * 4 + 2 * r + j]);
      }
    }
  }
};
} // namespace jq::l2::xform
