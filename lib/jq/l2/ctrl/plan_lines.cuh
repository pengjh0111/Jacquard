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
  // M5 replaces these Q16 snapping thresholds with transfer costs.
  int cluster = 1, ctaSnap = 65536, clusterSnap = 65536, globalSnap = 65536;
  int prefix = 0, drop = 0;
  bool temporal = false, resident = false;
};
// Intervals are half open. A boundary shared by adjacent workers is
// evaluated from exactly the same integer inputs on both CTAs.
struct Division {
  Line line;
  int blocks, grid;
  const int *ends = nullptr;
  int active = 0;
  __device__ __forceinline__ int prefixWorker(int e) const {
    return (e % grid) * line.groups + (e / grid) % line.groups;
  }
  __device__ __forceinline__ int owner(int end) const {
    int lo = 0, hi = grid * line.groups - 1;
    while (lo < hi) {
      int mid = (lo + hi) / 2;
      if (split(mid + 1) < end)
        lo = mid + 1;
      else
        hi = mid;
    }
    return lo;
  }
  __device__ __forceinline__ static int snap(int point, int stride, int sigma) {
    int near = (point + stride / 2) / stride * stride;
    return int64_t(abs(near - point)) * 65536 < int64_t(sigma) * stride ? near : point;
  }
  // Prefix pages have already been assigned. Only the shortened first
  // tile of each active expert changes the grid of legal row boundaries.
  __device__ __forceinline__ int align(int point, int sigma) const {
    if (!line.prefix)
      return snap(point, line.pages * line.pair, sigma);
    int lo = 0, hi = active;
    while (lo < hi) {
      int mid = (lo + hi) / 2;
      if (ends[mid + 1] <= point)
        lo = mid + 1;
      else
        hi = mid;
    }
    int begin = ends[lo], first = line.pages - line.prefix;
    int rel = point - begin;
    if (rel < first) {
      int near = 2 * rel < first ? 0 : first;
      return int64_t(abs(near - rel)) * 65536 < int64_t(sigma) * line.pages ? begin + near : point;
    }
    return begin + first + snap(rel - first, line.pages, sigma);
  }
  __device__ __forceinline__ int edge(int rank, int sigma) const {
    int64_t total = int64_t(blocks) * line.rows * line.pages - active * line.prefix;
    return align(total * rank / grid, sigma);
  }
  __device__ __forceinline__ int cta(int rank) const {
    int last = rank / line.cluster * line.cluster;
    int boundary = edge(last, line.globalSnap);
    if (line.cluster == 1 || !rank)
      return boundary;
    // The prefix maximum of two monotone sequences prevents crossed
    // boundaries when adjacent ranks use different thresholds.
    return max(boundary, edge(rank - (rank == last), line.clusterSnap));
  }
  __device__ __forceinline__ int split(int w) const {
    int rank = w / line.groups, wg = w % line.groups;
    int a = cta(rank);
    if (!wg)
      return a;
    int b = cta(rank + 1);
    return max(a, min(b, align(a + (b - a) * wg / line.groups, line.ctaSnap)));
  }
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
  int *ends = nullptr;
  __device__ __forceinline__ void compact(Line up) const {
    ends[0] = 0;
    for (int i = 0; i < active; ++i) {
      int e = scratch[i];
      int n = (offsets[e + 1] - offsets[e] + up.maxN - 1) / up.maxN;
      ends[i + 1] = ends[i] + n * up.rows * up.pages - up.prefix;
    }
  }
  __device__ __forceinline__ static int variant(Line l, int count) {
    int width = 32 - __clz(min(count, l.maxN) - 1);
    return __ffs(l.variants & (-1u << width)) - 1;
  }
  __device__ __forceinline__ l1::Command seed(Line l, int e) const {
    int count = offsets[e + 1] - offsets[e];
    l1::Command cmd{};
    cmd.opcode = count ? l.run : l.drop;
    cmd.line = l.id;
    cmd.expert = e;
    cmd.pages = l.prefix;
    cmd.offset = offsets[e];
    cmd.len = min(count, l.maxN);
    cmd.flags = l1::Prefix | l1::First;
    cmd.variant = count ? variant(l, count) : 0;
    cmd.wait = cmd.notify = kNoEvent;
    return cmd;
  }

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

  // Only lane zero publishes. Every CTA derives its interval locally.
  template <class Publish>
  __device__ __forceinline__ void segment(Line l, int priorRows, int rank, int grid, int wg,
                                          Publish &publish) const {
    Division d{l, blocks, grid, ends, active};
    int worker = rank * l.groups + wg;
    int begin = l.pair == 1 ? d.split(worker) : d.cta(rank) + wg * l.pages;
    int end = l.pair == 1 ? d.split(worker + 1) : d.cta(rank + 1);
    int base = 0;
    // Delay a resident command until its successor determines the release.
    l1::Command pending{};
    bool held = false, phase = false;
    auto append = [&](l1::Command cmd) {
      if (!l.resident) {
        publish(wg, cmd);
        return;
      }
      bool run = cmd.opcode == l.run;
      if (held) {
        if (run && pending.offset == cmd.offset)
          cmd.flags |= l1::ActReuse;
        else {
          pending.flags |= l1::ActRelease;
          phase = !phase;
        }
        publish(wg, pending);
      }
      held = run;
      if (run) {
        if (phase)
          cmd.flags |= l1::ActPhase;
        pending = cmd;
      } else
        publish(wg, cmd);
    };
    for (int a = 0; a < active && (l.prefix || begin < end); ++a) {
      int e = scratch[a], count = offsets[e + 1] - offsets[e], nb = (count + l.maxN - 1) / l.maxN;
      int limit = base + l.rows * nb * l.pages - l.prefix;
      // Inserting the seed before this expert (rather than before all
      // experts) keeps blocking handoffs in a common global order.
      if (l.prefix && d.prefixWorker(e) == worker) {
        auto cmd = seed(l, e);
        cmd.target = d.owner(base + l.pages - l.prefix);
        append(cmd);
      }
      if (begin < limit && begin < end) {
        uint32_t event = l.event + e;
        uint32_t target = priorRows * nb;
        l1::Command cmd{};
        cmd.line = l.id;
        cmd.expert = e;
        cmd.wait = priorRows ? event : kNoEvent;
        cmd.target = target;
        cmd.notify = kNoEvent;
        if (priorRows) {
          cmd.opcode = l.wait;
          append(cmd);
        }
        cmd.opcode = l.run;

        cmd.variant = variant(l, count);
        while (begin < min(end, limit)) {
          int index = (begin - base + l.prefix) / l.pages;
          cmd.page = (begin - base + l.prefix) % l.pages;
          cmd.pages = min(l.pages - cmd.page, end - begin);
          cmd.flags =
              (!cmd.page ? l1::First : 0) | (cmd.page + cmd.pages == l.pages ? l1::Last : 0);
          if (l.prefix && !index)
            cmd.flags |= l1::Head;
          if (nb > 1)
            cmd.flags |= l1::Reuse;
          cmd.notify = !priorRows && (cmd.flags & l1::Last) ? event : kNoEvent;
          begin += cmd.pages + (l.pair - 1) * l.pages;
          if (l.temporal) {
            int tile = index / l.pair;
            cmd.row = tile / nb * l.pair + index % l.pair;
            cmd.block = tile % nb;
          } else {
            cmd.row = index % l.rows;
            cmd.block = index / l.rows;
          }
          int first = cmd.block * l.maxN;
          cmd.offset = offsets[e] + first;
          cmd.len = min(count - first, l.maxN);
          append(cmd);
        }
      }
      base = limit;
    }
    if (held) {
      pending.flags |= l1::ActRelease;
      publish(wg, pending);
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
