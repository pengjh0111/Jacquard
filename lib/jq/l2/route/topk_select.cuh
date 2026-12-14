#pragma once

#include "jq/common/types.cuh"
#include "jq/registry/traits.h"
#include <climits>
#include <cmath>
#include <math_constants.h>

namespace jq::l2::route {
template <int MaxPerLane, int MaxK> struct TopkSelect {
  static constexpr reg::OpTraits kTraits{
      .name = "topk_select",
      .cls = "route",
      .role = "compute",
      .header = "jq/l2/route/topk_select.cuh",
      .cpp = "jq::l2::route::TopkSelect",
      .requirements = R"json({})json",
      .params = R"json({"score":["softmax"],"MaxPerLane":[16],"MaxK":[32]})json",
      .implements = "jq_tile.topk_select",
      .templ = "MaxPerLane,MaxK",
      .maxK = 32,
      .maxE = 512};

  // One auxiliary warp selects either a whole local replica or one distributed
  // token range. Only the designated replica exports the ABI results.
  template <class Logits, bool Replica>
  __device__ __forceinline__ static void unit(const float *partials, int32_t *ids, float *weights,
                                              int32_t *localIds, float *localWeights, bool writer,
                                              int begin, int end, int bucket, int valid, int stride,
                                              int experts, int topK, int splits, bool renorm) {
    for (int b = begin; b < end; ++b) {
      run<Logits>(partials, Replica ? localIds : ids, Replica ? localWeights : weights, b, bucket,
                  valid, stride, experts, topK, splits, renorm);
      if constexpr (Replica) {
        __syncwarp();
        int lane = threadIdx.x % warpSize;
        if (writer && lane < topK && b < bucket) {
          int p = b * topK + lane;
          ids[p] = localIds[p];
          weights[p] = localWeights[p];
        }
      }
    }
    __syncwarp();
  }

  template <class Logits>
  __device__ __forceinline__ static void run(const float *partials, int32_t *ids, float *weights,
                                             int b, int bucket, int valid, int stride, int experts,
                                             int topK, int splits, bool renorm) {
    if (b >= bucket)
      return;
    int lane = threadIdx.x % warpSize;
    ids += static_cast<int64_t>(b) * topK;
    weights += static_cast<int64_t>(b) * topK;
    if (b >= valid) {
      if (lane < topK) {
        ids[lane] = -1;
        weights[lane] = 0;
      }
      return;
    }
    float logits[MaxPerLane];
    float maximum = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < MaxPerLane; ++i) {
      int e = lane + i * warpSize;
      float value = -CUDART_INF_F;
      if (e < experts) {
        value = 0;
        for (int s = 0; s < splits; ++s)
          value += partials[(static_cast<int64_t>(s) * stride + b) * experts + e];
        value = static_cast<float>(Logits(value));
      }
      logits[i] = value;
      maximum = fmaxf(maximum, value);
    }
    for (int delta = warpSize / 2; delta > 0; delta /= 2)
      maximum = fmaxf(maximum, __shfl_xor_sync(fullWarpMask, maximum, delta));
    float total = 0;
#pragma unroll
    for (int i = 0; i < MaxPerLane; ++i)
      if (lane + i * warpSize < experts)
        total += expf(logits[i] - maximum);
    for (int delta = warpSize / 2; delta > 0; delta /= 2)
      total += __shfl_xor_sync(fullWarpMask, total, delta);

    unsigned selected = 0;
    float selectedTotal = 0;
    for (int k = 0; k < topK; ++k) {
      float best = -CUDART_INF_F;
      int id = INT_MAX;
#pragma unroll
      for (int i = 0; i < MaxPerLane; ++i) {
        int candidate = lane + i * warpSize;
        if (candidate < experts && !(selected & (1u << i)) &&
            (logits[i] > best || (logits[i] == best && candidate < id))) {
          best = logits[i];
          id = candidate;
        }
      }
      for (int delta = warpSize / 2; delta > 0; delta /= 2) {
        float other = __shfl_xor_sync(fullWarpMask, best, delta);
        int otherId = __shfl_xor_sync(fullWarpMask, id, delta);
        if (other > best || (other == best && otherId < id)) {
          best = other;
          id = otherId;
        }
      }
      if (id % warpSize == lane)
        selected |= 1u << (id / warpSize);
      if (lane == 0) {
        ids[k] = id;
        float probability = expf(best - maximum) / total;
        weights[k] = probability;
        selectedTotal += probability;
      }
    }
    if (lane == 0 && renorm)
      for (int k = 0; k < topK; ++k)
        weights[k] /= selectedTotal;
  }
};
} // namespace jq::l2::route
