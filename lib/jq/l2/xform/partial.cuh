#pragma once
#include "jq/common/types.cuh"
#include "jq/l0/sync.cuh"
#include "jq/l1/counters.cuh"
#include "jq/l2/xform/epi_store_f32.cuh"

namespace jq::l2::xform {

// Each part packs only the active rows of the logical token-by-output tile.
// The elected group sums in part order, including its own slot at that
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
  template <int Groups = 1, bool Token = false, bool ShareWeight = false, int S, int F,
            class Stamp = Silent>
  __device__ __forceinline__ bool merge(unsigned part, unsigned count, float (&acc)[S][F],
                                        unsigned length, Stamp stamp = {}) const {
    constexpr unsigned participants = Groups * threadsPerGroup;
    unsigned lane = threadIdx.x % participants;
    unsigned half = lane / threadsPerGroup;
    constexpr unsigned height = Token ? 2 * F : 64 * S;
    constexpr unsigned width = height * (ShareWeight ? 1 : Groups);
    const auto coord = AccumulatorLane::get();
    unsigned stride = length * width;
    auto visit = [&](auto apply) {
#pragma unroll
      for (int s = 0; s < S; ++s)
#pragma unroll
        for (int f = 0; f < F; ++f) {
          unsigned m = coord.row + 8 * ((f / 2) % 2);
          unsigned n = coord.token + 8 * (f / 4) + f % 2;
          unsigned token = Token ? m : n + (ShareWeight ? half * 2 * F : 0);
          unsigned row = Token ? n : m + 64 * s + (ShareWeight ? 0 : half * height);
          if (token < length)
            apply(acc[s][f], token * width + row);
        }
    };
    visit([&](float value, unsigned index) { parts[part * stride + index] = value; });
    l0::named_bar_sync(barrier, participants);
    stamp(1);
    if (!lane)
      *winner = counters.arrive_last(event, 1, count);
    l0::named_bar_sync(barrier, participants);
    stamp(2);
    if (!*winner)
      return false;
    for (unsigned i = 0; i < count; ++i)
      visit([&](float &value, unsigned index) {
        value = __fadd_rn(i ? value : 0.0f, parts[i * stride + index]);
      });
    return true;
  }
};
} // namespace jq::l2::xform
