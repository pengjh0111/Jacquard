#pragma once
#include "jq/l1/rows.cuh"
#include "jq/l2/route/combine_unit.cuh"
#include "jq/l2/xform/epi_store_f32.cuh"

namespace jq::l2::xform {
template <int M, int S, int N> struct EpiWeightedSlot {
  static constexpr reg::OpTraits kTraits{.name = "epi_weighted_slot",
                                         .cls = "xform",
                                         .role = "compute",
                                         .header = "jq/l2/xform/epi_weighted_slot.cuh",
                                         .cpp = "jq::l2::xform::EpiWeightedSlot",
                                         .requirements = R"({"mma.family":"warpgroup_async"})",
                                         .params =
                                             R"({"M":[64],"S":[1,2],"N":[8,16,32,64,128,256]})",
                                         .implements = "jq_warp.finish.weighted_slot",
                                         .templ = "M,S,N"};
  template <class T, class Finished>
  __device__ __forceinline__ static int run(const float (&acc)[S][M * N / threadsPerGroup],
                                            CsrPairs rows, int len, int tile, const float *weights,
                                            float *slots, const route::CombineUnit<T> &combine,
                                            int barrier, Finished finished) {
    auto lane = AccumulatorLane::get();
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        int token = j * 8 + lane.token + t;
        if (token >= len)
          continue;
        int pair = rows.row(token);
        float weight = weights[pair];
#pragma unroll
        for (int s = 0; s < S; ++s) {
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            int h = (tile * S + s) * M + lane.row + 8 * r;
            if (h < combine.hidden)
              slots[int64_t(pair) * combine.hidden + h] = weight * acc[s][j * 4 + t + 2 * r];
          }
        }
      }
    }
    finished();
    return combine.arrive(CsrTokens{rows}, len, tile, barrier);
  }
};
} // namespace jq::l2::xform
