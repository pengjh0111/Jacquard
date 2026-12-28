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
                                         .implements = "warp.reduce.combine",
                                         .templ = "T",
                                         .handoff = "final_store",
                                         .participantWarps = 1};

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
  // A panel gets just enough lanes for one row of vectors. Process
  // independent last arrivals in parallel even when tokens are unordered.
  __device__ __forceinline__ void sum(int block, int tile, int column) const {
    for (int t = block * tokens; t < min((block + 1) * tokens, length); ++t) {
      for (int h = tile * width + column * lengthV; h < min(hidden, (tile + 1) * width);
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

  template <class Rows>
  __device__ __forceinline__ int arrive(Rows rows, int len, int tile, unsigned credit = 1,
                                        unsigned goal = 1) const {
    int lane = threadIdx.x % warpSize;
    int completed = 0;
    int columns = min(int(warpSize), width / lengthV);
    int group = lane / columns, groups = warpSize / columns;
    for (int first = 0; first < len; first += warpSize) {
      int block = 0;
      bool owner = false;
      if (first + lane < len) {
        block = rows.row(first + lane) / tokens;
        int index = base + block * ((hidden + width - 1) / width) + tile;
        owner = counters.arrive_last(index, credit, targets[block] * goal);
      }
      unsigned winners = __ballot_sync(fullWarpMask, owner);
      completed += __popc(winners);
      // The RMW winner acquired every producer's slot writes. Publish
      // that acquisition to the other lanes before any of them sums.
      __syncwarp();
      while (winners) {
        int source = -1;
        for (int g = 0; g < groups && winners; ++g) {
          if (g == group)
            source = __ffs(winners) - 1;
          winners &= winners - 1;
        }
        int selected = __shfl_sync(fullWarpMask, block, max(0, source));
        if (source >= 0)
          sum(selected, tile, lane % columns);
      }
    }
    return completed;
  }

  // Count all producer panels intersecting a wider acknowledgement.
  // One contiguous store can discharge both credits. A short terminal
  // interval needs only the credits for its actual producer panels.
  template <class Rows>
  __device__ __forceinline__ int arriveWide(Rows rows, int len, int first, int panels) const {
    CombineUnit wide = *this;
    wide.width *= 2;
    int completed = 0;
    int total = (hidden + width - 1) / width;
    for (int end = first + panels; first < end;) {
      int tile = first / 2;
      int stop = min(end, (tile + 1) * 2);
      completed += wide.arrive(rows, len, tile, stop - first, min(2, total - tile * 2));
      first = stop;
    }
    return completed;
  }
};
} // namespace jq::l2::route
