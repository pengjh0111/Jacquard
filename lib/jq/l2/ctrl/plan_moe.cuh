#pragma once

#include "jq/l0/sync.cuh"
#include "jq/registry/traits.h"

namespace jq::l2::ctrl {
struct PlanMoE {
  static constexpr reg::OpTraits kTraits{.name = "plan_moe",
                                         .cls = "ctrl",
                                         .role = "controller",
                                         .header = "jq/l2/ctrl/plan_moe.cuh",
                                         .cpp = "jq::l2::ctrl::PlanMoE",
                                         .requirements = R"json({})json",
                                         .params = R"json({})json",
                                         .implements = "jq_tile.route_plan",
                                         .templ = ""};

  __device__ __forceinline__ static void run(const int32_t *ids, int valid, int experts, int k,
                                             uint32_t *counts, uint32_t *offsets, uint32_t *pairs) {
    int lane = threadIdx.x % warpSize;
    for (int e = lane; e < experts; e += warpSize)
      counts[e] = 0;
    __syncwarp();
    int length = valid * k;
    for (int p = lane; p < length; p += warpSize) {
      int e = ids[p];
      if (e >= 0)
        atomicAdd(counts + e, 1u);
    }
    __syncwarp();

    if (lane == 0)
      offsets[0] = 0;
    uint32_t carry = 0;
    for (int base = 0; base < experts; base += warpSize) {
      int e = base + lane;
      uint32_t owned = e < experts ? counts[e] : 0;
      uint32_t sum = owned;
      for (int delta = 1; delta < warpSize; delta *= 2) {
        uint32_t earlier = __shfl_up_sync(fullWarpMask, sum, delta);
        if (lane >= delta)
          sum += earlier;
      }
      if (e < experts) {
        offsets[e + 1] = carry + sum;
        counts[e] = carry + sum - owned;
      }
      carry += __shfl_sync(fullWarpMask, sum, warpSize - 1);
    }
    __syncwarp();

    const uint32_t lower = l0::lanemask_lt();
    for (int base = 0; base < length; base += warpSize) {
      int p = base + lane;
      int e = p < length ? ids[p] : -1;
      uint32_t peers = l0::match_any(e);
      int rank = __popc(peers & lower);
      if (e >= 0)
        pairs[counts[e] + rank] = p;
      __syncwarp();
      if (e >= 0 && rank == 0)
        counts[e] += __popc(peers);
      __syncwarp();
    }
  }
};
} // namespace jq::l2::ctrl
