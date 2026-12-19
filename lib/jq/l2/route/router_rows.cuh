#pragma once

#include "jq/common/types.cuh"
#include "jq/registry/traits.h"
#include <cmath>

namespace jq::l2::route {
template <class T> struct RouterRows {
  static constexpr reg::OpTraits kTraits{.name = "router_rows",
                                         .cls = "route",
                                         .role = "compute",
                                         .header = "jq/l2/route/router_rows.cuh",
                                         .cpp = "jq::l2::route::RouterRows",
                                         .params = R"({"T":["bf16","f16"]})",
                                         .implements = "jq_warp.router.rows",
                                         .templ = "T"};
  __device__ __forceinline__ static void run(const T *x, const T *w, float *logits, int hidden,
                                             int experts, int valid, int start, int count, int warp,
                                             int warps, int begin = 0, int end = -1) {
    if (end < 0)
      end = hidden;
    int lane = threadIdx.x % warpSize;
    for (int i = warp; i < valid * count; i += warps) {
      int token = i / count, row = start + i % count;
      float value = 0;
      for (int h = begin + lane; h < end; h += warpSize)
        value = fmaf(float(x[token * hidden + h]), float(w[row * hidden + h]), value);
      for (int d = warpSize / 2; d; d /= 2)
        value += __shfl_down_sync(fullWarpMask, value, d);
      if (!lane)
        logits[token * experts + row] = value;
    }
  }
};
} // namespace jq::l2::route
