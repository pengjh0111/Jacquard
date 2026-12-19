#pragma once

#include "jq/common/types.cuh"
#include "jq/l1/counters.cuh"
#include "jq/registry/traits.h"
#include <climits>
#include <cmath>
#include <math_constants.h>

namespace jq::l2::route {
struct TokenLists {
  unsigned *count, *pairs;
  unsigned stride;
  l1::Counters counters;
  unsigned done;

  // One warp publishes a complete select unit. List offsets are private
  // until all units have released their completion increments.
  __device__ __forceinline__ void append(const int32_t *ids, int token, int k) const {
    int choice = threadIdx.x % warpSize;
    if (choice < k) {
      unsigned p = token * k + choice;
      int expert = ids[p];
      if (expert >= 0) {
        unsigned pos = atomicAdd(count + expert, 1u);
        pairs[expert * stride + pos] = p;
      }
    }
  }
  __device__ __forceinline__ void publish() const {
    __syncwarp();
    if (!(threadIdx.x % warpSize))
      l0::atom_add_acq_rel_gpu(counters.base + done, 1);
  }
};

template <int MaxPerLane, int MaxK> struct TopkSelect {
  static constexpr reg::OpTraits kTraits{
      .name = "topk_select",
      .cls = "route",
      .role = "compute",
      .header = "jq/l2/route/topk_select.cuh",
      .cpp = "jq::l2::route::TopkSelect",
      .requirements = R"json({})json",
      .params = R"json({"score":["softmax"],"MaxPerLane":[16],"MaxK":[32]})json",
      .implements = "jq_warp.select",
      .templ = "MaxPerLane,MaxK",
      .maxK = 32,
      .maxE = 512};

  template <class Logits, int Splits, bool Internal>
  __device__ __forceinline__ static void select(const float *partials, int32_t *ids, float *weights,
                                                int first, int end, int valid, int stride,
                                                int experts, int k, bool renorm, TokenLists lists) {
    for (int t = first; t < end; ++t) {
      if constexpr (Internal) {
        run<Logits, Splits>(partials, ids, weights, t, stride, valid, stride, experts, k, renorm);
        __syncwarp();
      }
      if (t < valid)
        lists.append(ids, t, k);
    }
    lists.publish();
  }

  // Each warp in the compute group processes a strided subset of this
  // token range. Only the designated replica exports the ABI results.
  template <class Logits, bool Replica, int Splits>
  __device__ __forceinline__ static void unit(const float *partials, int32_t *ids, float *weights,
                                              int32_t *localIds, float *localWeights, bool writer,
                                              int begin, int end, int bucket, int valid, int stride,
                                              int experts, int topK, bool renorm) {
    for (int b = begin + threadIdx.x / warpSize % warpsPerGroup; b < end; b += warpsPerGroup) {
      run<Logits, Splits>(partials, Replica ? localIds : ids, Replica ? localWeights : weights, b,
                          bucket, valid, stride, experts, topK, renorm);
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

  template <class Logits, int Splits>
  __device__ __forceinline__ static void run(const float *partials, int32_t *ids, float *weights,
                                             int b, int bucket, int valid, int stride, int experts,
                                             int topK, bool renorm) {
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
    // Vectorize consecutive experts when the row stride preserves alignment.
    // The scalar width is the exact layout for unaligned rows.
    constexpr int Pack = 4;
    auto index = [&](int i) {
      return experts % Pack ? lane + i * warpSize
                            : (lane + (i / Pack) * warpSize) * Pack + i % Pack;
    };
#pragma unroll
    for (int i = 0; i < MaxPerLane; i += Pack) {
      float sums[Pack] = {};
#pragma unroll
      for (int s = 0; s < Splits; ++s) {
        auto *base = partials + (int64_t(s) * stride + b) * experts;
        if (experts % Pack == 0) {
          if (index(i) < experts) {
            auto v = *reinterpret_cast<const float4 *>(base + index(i));
            sums[0] += v.x;
            sums[1] += v.y;
            sums[2] += v.z;
            sums[3] += v.w;
          }
        } else {
#pragma unroll
          for (int j = 0; j < Pack; ++j)
            if (index(i + j) < experts)
              sums[j] += base[index(i + j)];
        }
      }
#pragma unroll
      for (int j = 0; j < Pack; ++j) {
        float v = index(i + j) < experts ? static_cast<float>(Logits(sums[j])) : -CUDART_INF_F;
        logits[i + j] = v;
        maximum = fmaxf(maximum, v);
      }
    }
    for (int delta = warpSize / 2; delta > 0; delta /= 2)
      maximum = fmaxf(maximum, __shfl_xor_sync(fullWarpMask, maximum, delta));
    float total = 0;
#pragma unroll
    for (int i = 0; i < MaxPerLane; ++i)
      if (index(i) < experts)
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
        int candidate = index(i);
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
#pragma unroll
      for (int i = 0; i < MaxPerLane; ++i)
        if (index(i) == id)
          selected |= 1u << i;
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
