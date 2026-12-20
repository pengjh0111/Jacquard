#pragma once
#include "jq/common/types.cuh"
#include "jq/l0/sync.cuh"
#include "jq/l1/counters.cuh"

namespace jq::l2::xform {

// Each slot holds one complete warpgroup fragment in lane-major stripes.
// The elected group sums in part order, including its own register at that
// exact position. No sender polls the other contributors.
struct LastArrival {
  float *parts;
  l1::Counters counters;
  uint32_t event;
  int barrier;
  uint32_t *winner;

  struct Silent {
    __device__ void operator()(int) const {}
  };
  template <int Groups = 1, int S, int F, class Stamp = Silent>
  __device__ __forceinline__ bool merge(unsigned part, unsigned count, float (&acc)[S][F],
                                        Stamp stamp = {}) const {
    constexpr int participants = Groups * threadsPerGroup;
    int lane = threadIdx.x % participants;
    constexpr unsigned stride = S * F * participants;
#pragma unroll
    for (int s = 0; s < S; ++s)
#pragma unroll
      for (int f = 0; f < F; ++f)
        parts[part * stride + (s * F + f) * participants + lane] = acc[s][f];
    l0::named_bar_sync(barrier, participants);
    stamp(1);
    if (!lane)
      *winner = counters.arrive_last(event, 1, count);
    l0::named_bar_sync(barrier, participants);
    stamp(2);
    if (!*winner)
      return false;
#pragma unroll
    for (int s = 0; s < S; ++s)
#pragma unroll
      for (int f = 0; f < F; ++f) {
        float sum = 0;
        for (unsigned i = 0; i < count; ++i) {
          float v = i == part ? acc[s][f] : parts[i * stride + (s * F + f) * participants + lane];
          sum = __fadd_rn(sum, v);
        }
        acc[s][f] = sum;
      }
    return true;
  }
};

} // namespace jq::l2::xform
