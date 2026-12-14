#pragma once
#include "jq/common/types.cuh"
#include "jq/l0/sync.cuh"
#include "jq/l1/counters.cuh"
#include "jq/registry/traits.h"

namespace jq::l2::route {
template <class T> struct CombineUnit {
  static constexpr reg::OpTraits kTraits{.name = "combine_unit",
                                         .cls = "route",
                                         .role = "compute",
                                         .header = "jq/l2/route/combine_unit.cuh",
                                         .cpp = "jq::l2::route::CombineUnit",
                                         .params = R"({"T":["bf16","f16"]})",
                                         .implements = "jq_warp.reduce.combine",
                                         .templ = "T"};

  const int32_t *ids;
  const float *slots, *shared;
  T *out;
  const uint32_t *targets;
  l1::Counters counters;
  int base, hidden, k, bucket, valid, tokens, width;

  __device__ __forceinline__ void sum(int block, int tile) const {
    int lane = threadIdx.x % warpSize;
    for (int t = block * tokens; t < min((block + 1) * tokens, bucket); ++t) {
      for (int h = tile * width + lane; h < min(hidden, (tile + 1) * width); h += warpSize) {
        float value = 0;
        auto index = int64_t(t) * hidden + h;
        if (t < valid) {
          for (int j = 0; j < k; ++j) {
            int p = t * k + j;
            if (ids[p] >= 0)
              value += slots[int64_t(p) * hidden + h];
          }
          if (shared)
            value += shared[index];
        }
        out[index] = T(value);
      }
    }
  }

  // After the WG store fence, exactly one warp contributes each contiguous
  // run of tokens from this block. CSR order is increasing in pair number.
  template <class Rows>
  __device__ __forceinline__ int arrive(Rows rows, int len, int tile, int barrier) const {
    l0::named_bar_sync(barrier, threadsPerGroup);
    int lane = threadIdx.x % warpSize;
    int warp = threadIdx.x / warpSize % warpsPerGroup;
    int completed = 0;
    for (int first = warp; first < len; first += warpsPerGroup) {
      int block = rows.row(first) / tokens;
      if (first && rows.row(first - 1) / tokens == block)
        continue;
      int last = first + 1;
      while (last < len && rows.row(last) / tokens == block)
        ++last;
      int index = base + block * ((hidden + width - 1) / width) + tile;
      int owner = !lane && counters.arrive_last(index, last - first, targets[block]);
      if (__shfl_sync(fullWarpMask, owner, 0)) {
        sum(block, tile);
        ++completed;
      }
    }
    return completed;
  }
};
} // namespace jq::l2::route
