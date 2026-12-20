#pragma once
#include "jq/common/types.cuh"
#include "jq/l0/sync.cuh"
#include "jq/l1/counters.cuh"
#include "jq/registry/traits.h"

namespace jq::l2::route {
template <class T> struct CombineUnit {
  static constexpr reg::OpTraits kTraits{.name = "combine_unit",
                                         .cls = "route",
                                         .header = "jq/l2/route/combine_unit.cuh",
                                         .cpp = "jq::l2::route::CombineUnit",
                                         .params = R"({"T":["bf16","f16"]})",
                                         .implements = "jq_warp.reduce.combine",
                                         .templ = "T"};

  const int32_t *ids;
  const T *slots, *shared;
  T *out;
  const uint32_t *targets;
  l1::Counters counters;
  int base, hidden, k, length, valid, tokens, width;

  // Workspace rows and tile boundaries are aligned to a complete vector.
  static constexpr int lengthV = sizeof(uint4) / sizeof(T);
  struct alignas(16) Vector {
    T x[lengthV];
  };
  __device__ __forceinline__ void sum(int block, int tile) const {
    int lane = threadIdx.x % warpSize;
    for (int t = block * tokens; t < min((block + 1) * tokens, length); ++t) {
      for (int h = tile * width + lane * lengthV; h < min(hidden, (tile + 1) * width);
           h += warpSize * lengthV) {
        float sum[lengthV] = {};
        auto add = [&](const T *row) {
          auto values = *reinterpret_cast<const Vector *>(row + h);
#pragma unroll
          for (int i = 0; i < lengthV; ++i)
            sum[i] += float(values.x[i]);
        };
        auto index = int64_t(t) * hidden;
        if (t < valid) {
          for (int j = 0; j < k; ++j) {
            int p = t * k + j;
            if (ids[p] >= 0)
              add(slots + int64_t(p) * hidden);
          }
          if (shared)
            add(shared + index);
        }
        Vector values;
#pragma unroll
        for (int i = 0; i < lengthV; ++i)
          values.x[i] = T(sum[i]);
        *reinterpret_cast<Vector *>(out + index + h) = values;
      }
    }
  }

  template <class Rows> __device__ __forceinline__ int arrive(Rows rows, int len, int tile) const {
    int lane = threadIdx.x % warpSize;
    int completed = 0;
    for (int first = 0; first < len; ++first) {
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
