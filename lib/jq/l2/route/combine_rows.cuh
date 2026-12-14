#pragma once

#include "jq/common/types.cuh"
#include "jq/l1/counters.cuh"
#include "jq/registry/traits.h"
#include <cmath>

namespace jq::l2::route {
template <class T> struct CombineRows {
  static constexpr reg::OpTraits kTraits{.name = "combine_rows",
                                         .cls = "route",
                                         .role = "compute",
                                         .header = "jq/l2/route/combine_rows.cuh",
                                         .cpp = "jq::l2::route::CombineRows",
                                         .requirements = R"json({})json",
                                         .params = R"json({"T":["bf16","f16"]})json",
                                         .implements = "jq_tile.combine",
                                         .templ = "T"};

  __device__ __forceinline__ static void run(const float *staging, const int32_t *ids,
                                             const float *weights, T *out, int b, int bucket,
                                             int valid, int hidden, int k, int tiles,
                                             int sharedBase, l1::Counters events, uint32_t event) {
    if (b >= bucket)
      return;
    int lane = threadIdx.x % warpSize;
    out += static_cast<int64_t>(b) * hidden;
    if (b >= valid) {
      for (int h = lane; h < hidden; h += warpSize)
        out[h] = T(0.0f);
      return;
    }
    bool shared = sharedBase >= 0;
    int pair0 = b * k;
    ids += pair0;
    weights += pair0;
    if (lane == 0) {
      int count = shared;
      for (int j = 0; j < k; ++j)
        count += ids[j] >= 0;
      events.wait(event + b, tiles * count);
    }
    __syncwarp();
    for (int h = lane * 4; h < hidden; h += warpSize * 4) {
      float4 acc{};
      for (int j = 0; j < k; ++j) {
        if (ids[j] >= 0) {
          const float *row = staging + static_cast<int64_t>(pair0 + j) * hidden + h;
          auto y = *reinterpret_cast<const float4 *>(row);
          float w = weights[j];
          acc = {fmaf(w, y.x, acc.x), fmaf(w, y.y, acc.y), fmaf(w, y.z, acc.z),
                 fmaf(w, y.w, acc.w)};
        }
      }
      if (shared) {
        const float *row = staging + static_cast<int64_t>(sharedBase + b) * hidden + h;
        auto y = *reinterpret_cast<const float4 *>(row);
        acc = {acc.x + y.x, acc.y + y.y, acc.z + y.z, acc.w + y.w};
      }
      out[h] = T(acc.x);
      out[h + 1] = T(acc.y);
      out[h + 2] = T(acc.z);
      out[h + 3] = T(acc.w);
    }
  }
};
} // namespace jq::l2::route
