#pragma once
#include "jq/l0/sync.cuh"
#include "jq/l1/commands.cuh"
#include "jq/l1/kernel_abi.h"
#include "jq/registry/traits.h"

namespace jq::l2::ctrl {
struct Line {
  int id, rows, pages, maxN, variants, groups, pair;
  int run, wait, finish;
  uint32_t event;
};
struct PlanLines {
  static constexpr reg::OpTraits kTraits{.name = "plan_lines",
                                         .cls = "ctrl",
                                         .role = "control",
                                         .header = "jq/l2/ctrl/plan_lines.cuh",
                                         .cpp = "jq::l2::ctrl::PlanLines",
                                         .implements = "jq_warp.plan",
                                         .templ = ""};

  uint32_t *scratch, *offsets, *pairs, *targets;
  int active, blocks;

  __device__ __forceinline__ static void csr(const int32_t *ids, int valid, int experts, int k,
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
  __device__ __forceinline__ void build(const int32_t *ids, int experts, int k, int bucket,
                                        int valid, int maxN, int tb, bool shared) {
    int lane = threadIdx.x % warpSize;
    for (int i = lane; i * tb < bucket; i += warpSize)
      targets[i] = shared ? min(tb, max(0, valid - i * tb)) : 0;
    __syncwarp();
    for (int p = lane; p < valid * k; p += warpSize)
      if (ids[p] >= 0)
        atomicAdd(targets + p / (k * tb), 1u);
    csr(ids, valid, experts, k, scratch, offsets, pairs);
    active = blocks = 0;
    for (int base = 0; base < experts; base += warpSize) {
      int e = base + lane;
      int count = e < experts ? int(offsets[e + 1] - offsets[e]) : 0;
      unsigned mask = __ballot_sync(fullWarpMask, count > 0);
      if (count)
        scratch[active + __popc(mask & l0::lanemask_lt())] = e;
      active += __popc(mask);
      int value = (count + maxN - 1) / maxN;
      for (int delta = warpSize / 2; delta; delta /= 2)
        value += __shfl_xor_sync(fullWarpMask, value, delta);
      blocks += value;
    }
    __syncwarp();
  }

  // M5 replaces equal-byte intervals and nearest-boundary snapping.
  __device__ __forceinline__ static int boundary(int rows, int pages, int rank, int workers,
                                                 int granularity) {
    int64_t point = int64_t(rows) * pages * rank / workers;
    int stride = pages * granularity;
    return int((point + stride / 2) / stride) * granularity;
  }

  // Only lane zero publishes. Every CTA derives its interval locally.
  template <class Publish>
  __device__ __forceinline__ void segment(Line l, int priorRows, int rank, int grid, int wg,
                                          Publish &publish) const {
    const int total = blocks * l.rows;
    int begin = boundary(total, l.pages, rank, grid, l.pair);
    int end = boundary(total, l.pages, rank + 1, grid, l.pair);
    if (l.pair == 1) {
      int a = boundary(end - begin, l.pages, wg, l.groups, 1);
      end = begin + boundary(end - begin, l.pages, wg + 1, l.groups, 1);
      begin += a;
    } else
      begin += wg;
    int base = 0;
    for (int a = 0; a < active && begin < end; ++a) {
      int e = scratch[a], count = offsets[e + 1] - offsets[e], nb = (count + l.maxN - 1) / l.maxN;
      int limit = base + l.rows * nb;
      if (begin < limit) {
        uint32_t event = l.event + e;
        uint32_t target = priorRows * nb;
        l1::Command cmd{};
        cmd.line = l.id;
        cmd.expert = e;
        cmd.wait = priorRows ? event : kNoEvent;
        cmd.target = target;
        cmd.notify = priorRows ? kNoEvent : event;
        if (priorRows) {
          cmd.opcode = l.wait;
          publish(wg, cmd);
        }
        cmd.opcode = l.run;
        cmd.flags = l1::First | l1::Last;
        cmd.pages = l.pages;
        int width = 32 - __clz(min(count, l.maxN) - 1);
        cmd.variant = __ffs(l.variants & (-1u << width)) - 1;
        for (; begin < min(end, limit); begin += l.pair) {
          int index = begin - base;
          cmd.row = index % l.rows;
          cmd.block = index / l.rows;
          int first = cmd.block * l.maxN;
          cmd.offset = offsets[e] + first;
          cmd.len = min(count - first, l.maxN);
          publish(wg, cmd);
        }
      }
      base = limit;
    }
  }

  template <class Publish>
  __device__ __forceinline__ void emit(Line up, Line down, int rank, int grid,
                                       Publish &publish) const {
    if (threadIdx.x % warpSize == 0)
      for (int wg = 0; wg < up.groups; ++wg) {
        segment(up, 0, rank, grid, wg, publish);
        segment(down, up.rows, rank, grid, wg, publish);
        l1::Command end{};
        end.opcode = up.finish;
        publish(wg, end);
      }
  }
};
} // namespace jq::l2::ctrl
