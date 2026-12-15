#pragma once
#include "jq/l0/atomic.cuh"
#include "jq/l0/cp_async.cuh"
#include "jq/l0/mbarrier.cuh"
#include "jq/l0/sync.cuh"
#include "jq/l1/commands.cuh"
#include "jq/l1/kernel_abi.h"
#include "jq/l2/ctrl/waterfill.cuh"
#include "jq/registry/traits.h"

namespace jq::l2::ctrl {
struct Line {
  int id, rows, pages, maxN;
  uint32_t variants;
  int groups, pair;
  int run, wait, finish;
  uint32_t event;
  // M5 replaces these Q16 snapping thresholds with transfer costs.
  int cluster = 1, ctaSnap = 65536, clusterSnap = 65536, globalSnap = 65536;
  int prefix = 0, drop = 0;
  bool temporal = false, resident = false, fit = false;
  const int *owners = nullptr;
};
// Intervals are half open. A boundary shared by adjacent workers is
// evaluated from exactly the same integer inputs on both CTAs.
struct Division {
  Line line;
  int blocks, grid;
  const int *ends = nullptr;
  int active = 0;
  const int *boundaries = nullptr;
  __device__ __forceinline__ int split(int w) const { return boundaries[w]; }
  __device__ __forceinline__ int prefixWorker(int e) const {
    if (line.owners)
      return line.owners[e];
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
    return int64_t(abs(near - point)) * 65536 <= int64_t(sigma) * stride ? near : point;
  }
  // A paired worker advances one K range on both rows. All positions for
  // ownership and snapping are measured in these shared activation pages.
  __device__ __forceinline__ Division workers() const {
    auto d = *this;
    d.line.rows /= line.pair;
    d.line.groups /= line.pair;
    d.line.pair = 1;
    return d;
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
      return int64_t(abs(near - rel)) * 65536 <= int64_t(sigma) * line.pages ? begin + near : point;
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
  __device__ __forceinline__ int boundary(int w) const {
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
  uint32_t *blockEnds = nullptr;
  __device__ __forceinline__ void compact(Line up) const {
    ends[0] = 0;
    for (int i = 0; i < active; ++i) {
      int e = scratch[i];
      int n = (offsets[e + 1] - offsets[e] + up.maxN - 1) / up.maxN;
      ends[i + 1] = ends[i] + n * (up.rows / up.pair) * up.pages - up.prefix;
    }
  }
  __device__ __forceinline__ static int variant(Line l, int count) {
    int first = (min(count, l.maxN) - 1) / 8;
    return __ffs(l.variants & (~0u << first));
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

  // Barrier 0 belongs to the CTA. Each compute group uses 1 + group.
  __device__ __forceinline__ static void sync() {
    l0::named_bar_sync(1 + warpsPerGroup, threadsPerGroup);
  }
  __device__ __forceinline__ static unsigned scan(unsigned v) {
    for (int d = 1; d < warpSize; d *= 2) {
      unsigned x = __shfl_up_sync(fullWarpMask, v, d);
      if (int(threadIdx.x % warpSize) >= d)
        v += x;
    }
    return v;
  }
  // The staged ID and the scattered CSR index occupy disjoint half words.
  // The final barrier separates the scatter from expansion to uint32_t.
  template <bool Local = false>
  __device__ __forceinline__ void build(const int32_t *ids, int experts, int k, int bucket,
                                        int valid, int maxN, int tb, bool shared) {
    int tid = threadIdx.x, warp = tid / warpSize, lane = tid % warpSize;
    int length = valid * k;
    auto *bar = reinterpret_cast<uint64_t *>(scratch);
    scratch += 2;
    auto *hist = scratch + warp * experts;
    auto *totals = scratch + warpsPerGroup * experts;
    auto *item = reinterpret_cast<ushort2 *>(pairs);
    if constexpr (!Local) {
      if (!tid)
        l0::mbar_init(bar, threadsPerGroup);
      sync();
      for (int p = tid * 4; p < length; p += 4 * threadsPerGroup)
        l0::cp_async_16_zfill(pairs + p, ids + p, min(16, 4 * (length - p)));
      l0::cp_async_arrive(bar);
    } else {
      for (int p = tid; p < length; p += threadsPerGroup)
        pairs[p] = ids[p];
    }
    for (int i = tid; i * tb < bucket; i += threadsPerGroup)
      targets[i] = shared ? min(tb, max(0, valid - i * tb)) : 0;
    if constexpr (!Local)
      l0::mbar_wait_parity(bar, 0);
    sync();
    for (int e = lane; e < experts; e += warpSize)
      hist[e] = 0;
    __syncwarp();
    int lo = length * warp / warpsPerGroup, hi = length * (warp + 1) / warpsPerGroup;
    auto lower = l0::lanemask_lt();
    for (int b = lo; b < hi; b += warpSize) {
      int p = b + lane;
      unsigned e = p < hi ? item[p].x : UINT16_MAX;
      unsigned same = l0::match_any(e);
      if (e < unsigned(experts) && !(same & lower))
        atomicAdd(hist + e, __popc(same));
      int block = p / (k * tb);
      unsigned validMask = __ballot_sync(fullWarpMask, e < unsigned(experts));
      unsigned here = l0::match_any(block) & validMask;
      if ((here >> lane & 1) && !(here & lower))
        atomicAdd(targets + block, __popc(here));
    }
    sync();
    unsigned carry = 0;
    if (!tid)
      offsets[0] = 0;
    for (int base = 0; base < experts; base += threadsPerGroup) {
      int e = base + tid;
      unsigned n = 0;
#pragma unroll
      for (int w = 0; w < warpsPerGroup; ++w)
        if (e < experts)
          n += scratch[w * experts + e];
      unsigned prefix = scan(n);
      if (lane == warpSize - 1)
        totals[warp] = prefix;
      sync();
      unsigned start = carry + prefix - n;
#pragma unroll
      for (int w = 0; w < warpsPerGroup; ++w) {
        unsigned t = totals[w];
        if (w < warp)
          start += t;
        carry += t;
      }
      if (e < experts) {
        offsets[e + 1] = start + n;
#pragma unroll
        for (int w = 0; w < warpsPerGroup; ++w) {
          auto &cursor = scratch[w * experts + e];
          auto count = cursor;
          cursor = start;
          start += count;
        }
      }
      sync();
    }
    for (int b = lo; b < hi; b += warpSize) {
      int p = b + lane;
      unsigned e = p < hi ? item[p].x : UINT16_MAX;
      unsigned peers = l0::match_any(e);
      int rank = __popc(peers & lower);
      unsigned start = 0;
      if (e < unsigned(experts) && !rank)
        start = atomicAdd(hist + e, __popc(peers));
      start = __shfl_sync(fullWarpMask, start, __ffs(peers) - 1);
      if (e < unsigned(experts))
        item[start + rank].y = p;
    }
    sync();
    for (unsigned i = tid; i < carry; i += threadsPerGroup)
      pairs[i] = item[i].y;
    active = blocks = 0;
    // All warps need the totals, only the first writes the compact list.
    for (int base = 0; base < experts; base += warpSize) {
      int e = base + lane;
      int n = e < experts ? int(offsets[e + 1] - offsets[e]) : 0;
      unsigned live = __ballot_sync(fullWarpMask, n > 0);
      unsigned prefix = scan((n + maxN - 1) / maxN);
      if (!warp && n) {
        int a = active + __popc(live & lower);
        scratch[a] = e;
        scratch[experts + a] = blocks + prefix;
      }
      active += __popc(live);
      blocks += __shfl_sync(fullWarpMask, prefix, warpSize - 1);
    }
    blockEnds = scratch + experts;
    sync();
  }

  // Rank the compact list using the two unused histogram planes. No atomics
  // or padded sentinels are needed for non-power-of-two expert counts.
  __device__ __forceinline__ void sortExperts(int experts, int width) {
    auto *ordered = scratch + 2 * experts;
    auto *endsByRank = ordered + experts;
    for (int i = threadIdx.x; i < active; i += threadsPerGroup) {
      int e = scratch[i];
      int n = offsets[e + 1] - offsets[e];
      int rank = 0, end = (n + width - 1) / width;
#pragma unroll 1
      for (int j = 0; j < active; ++j) {
        int other = scratch[j];
        int m = offsets[other + 1] - offsets[other];
        if (m > n || (m == n && other < e)) {
          ++rank;
          end += (m + width - 1) / width;
        }
      }
      ordered[rank] = e;
      endsByRank[rank] = end;
    }
    sync();
    scratch = ordered;
    blockEnds = endsByRank;
  }
  __device__ __forceinline__ RowPrices prices(Line l, Prices p, int a) const {
    int e = scratch[a], n = offsets[e + 1] - offsets[e];
    int nb = (n + l.maxN - 1) / l.maxN;
    int main = variant(l, n), tail = l.fit ? variant(l, n - (nb - 1) * l.maxN) : main;
    auto row = [&](int v, bool first) {
      return p.command + p.page(v, first) * l.pages + p.finish(v);
    };
    return {row(main, true), row(main, false), row(tail, false), nb, l.rows, l.temporal};
  }

  __device__ __forceinline__ int tailRank(Line l, Prices p, unsigned phi, Waterfill f) const {
    if (!phi)
      return active;
    if (!threadIdx.x)
      f.prefix[0] = 0;
    for (int i = threadIdx.x; i < active; i += threadsPerGroup) {
      auto r = prices(l, p, i);
      f.prefix[i + 1] = r.before(r.blocks * r.rows);
    }
    sync();
    f.scan<false>(f.prefix + 1, active, UINT32_MAX);
    unsigned total = f.prefix[active];
    int lo = 0, hi = active;
    while (lo < hi) {
      int mid = (lo + hi) / 2;
      if (uint64_t(total - f.prefix[mid]) * 65536 > uint64_t(total) * phi)
        lo = mid + 1;
      else
        hi = mid;
    }
    sync();
    return lo;
  }

  // The pool stores expert order and cumulative block counts, never rows.
  __device__ __forceinline__ void pool(Line up, Line down, Prices a, Prices b, Waterfill f,
                                       const unsigned *phi, unsigned *data, int experts) const {
    int u = tailRank(up, a, phi[0], f);
    int v = min(u, tailRank(down, b, phi[1], f));
    if (!threadIdx.x) {
      data[0] = active;
      data[1] = u;
      data[2] = v;
    }
    for (int i = threadIdx.x; i < active; i += threadsPerGroup) {
      data[3 + i] = scratch[i];
      data[3 + experts + i] = blockEnds[i];
    }
    sync();
  }

  __device__ __forceinline__ static l1::Command claim(const unsigned *data, int experts,
                                                      const unsigned *offsets, Line up, Line down,
                                                      bool merged, unsigned ticket, int end) {
    auto ids = data + 3, ends = ids + experts;
    int active = data[0], u = data[1], v = data[2];
    auto blocks = [&](int i) { return i ? int(ends[i - 1]) : 0; };
    auto units = [&](int i, int start, Line l) {
      return max(0, blocks(i) - blocks(start)) * l.rows;
    };
    bool second = !merged && ticket >= units(active, u, up);
    if (second)
      ticket -= units(active, u, up);
    auto before = [&](int i) {
      return (second ? 0 : units(i, u, up)) + ((merged || second) ? units(i, v, down) : 0);
    };
    l1::Command cmd{};
    cmd.opcode = end;
    cmd.wait = cmd.notify = kNoEvent;
    if (ticket >= before(active))
      return cmd;
    int lo = 0, hi = active;
    while (lo < hi) {
      int mid = (lo + hi) / 2;
      if (before(mid + 1) <= ticket)
        lo = mid + 1;
      else
        hi = mid;
    }
    int i = lo, e = ids[i], nb = blocks(i + 1) - blocks(i), j = ticket - before(i);
    if (merged) {
      int prior = i >= u ? up.rows * nb : 0;
      second = j >= prior;
      if (second)
        j -= prior;
    }
    auto l = second ? down : up;
    cmd.line = l.id;
    cmd.opcode = l.run;
    cmd.expert = e;
    cmd.block = l.temporal ? j % nb : j / l.rows;
    cmd.row = l.temporal ? j / nb : j % l.rows;
    cmd.offset = offsets[e] + cmd.block * l.maxN;
    cmd.len = min(l.maxN, int(offsets[e + 1] - cmd.offset));
    cmd.variant = variant(l, l.fit ? cmd.len : offsets[e + 1] - offsets[e]);
    cmd.pages = l.pages;
    cmd.flags = l1::First | l1::Last | (nb > 1 ? l1::Reuse : 0);
    if (second) {
      cmd.wait = l.event + e;
      cmd.target = up.rows * nb;
    } else
      cmd.notify = l.event + e;
    return cmd;
  }

  // Locate the expert by cumulative cost, then the row by closed-form
  // prefix sums. The seed's page charge belongs to its assigned worker.
  __device__ __forceinline__ Boundary locate(Line l, Prices p, const unsigned *prefix,
                                             unsigned target, unsigned sigma, Line other,
                                             Prices peer, bool merged, int otherActive) const {
    if (target == prefix[active])
      return {blocks * l.rows * l.pages - active * l.prefix, target, false,
              merged && otherActive ? int(blockEnds[otherActive - 1]) * other.rows * other.pages
                                    : 0};
    int lo = 0, hi = active;
    while (lo < hi) {
      int mid = (lo + hi) / 2;
      if (prefix[mid + 1] <= target)
        lo = mid + 1;
      else
        hi = mid;
    }
    int a = lo, start = a ? blockEnds[a - 1] : 0;
    auto r = prices(l, p, a);
    unsigned skip =
        l.prefix * p.page(variant(l, offsets[scratch[a] + 1] - offsets[scratch[a]]), true);
    unsigned origin = prefix[a];
    int second = 0;
    bool swap = false;
    if (merged) {
      auto extent = r.before(r.blocks * r.rows) - skip;
      swap = a < otherActive && target - origin >= extent;
      if (swap) {
        second = (start + r.blocks) * l.rows * l.pages - (a + 1) * l.prefix;
        origin += extent;
        skip = 0;
        l = other;
        p = peer;
        r = prices(l, p, a);
      } else
        second = (a < otherActive ? start
                  : otherActive   ? int(blockEnds[otherActive - 1])
                                  : 0) *
                 other.rows * other.pages;
    }
    unsigned rel = target - origin + skip;
    lo = 0;
    hi = r.blocks * l.rows;
    while (lo < hi) {
      int mid = (lo + hi) / 2;
      if (r.before(mid + 1) <= rel)
        lo = mid + 1;
      else
        hi = mid;
    }
    int i = lo, first = i ? 0 : l.prefix;
    int b = l.temporal ? i % r.blocks : i / l.rows;
    int e = scratch[a], n = offsets[e + 1] - offsets[e];
    unsigned page = p.page(variant(l, l.fit ? n - b * l.maxN : n), !b);
    unsigned left = r.before(i) + (i ? 0 : skip), right = r.before(i + 1);
    unsigned distance = min(rel - left, right - rel);
    int pos;
    if (uint64_t(distance) * 65536 <= uint64_t(sigma) * (right - left))
      pos = rel - left < right - rel ? first : l.pages;
    else
      pos = min(l.pages - 1, first + int((rel - left - min(p.command, rel - left)) / page));
    unsigned actual = pos == first     ? left
                      : pos == l.pages ? right
                                       : r.before(i) + p.command + page * pos;
    int consumed = (start * l.rows + i) * l.pages - (a + 1) * l.prefix + pos;
    return {swap ? second : consumed, origin + actual - skip, pos > first && pos < l.pages,
            swap ? consumed : second};
  }

  __device__ __forceinline__ void balance(Line line, int grid, int *out, Prices price, Waterfill f,
                                          int phase, Line other, Prices peer, int *second,
                                          int otherActive) const {
    auto d = Division{line, blocks, grid, ends, active}.workers();
    auto l = d.line;
    other.rows /= other.pair;
    bool merged = second != nullptr;
    if (!f.load) {
      price = {};
      peer = {};
    }
    int n = grid * l.groups;
    unsigned *base = f.workers + phase * 2 * n, *finish = base + n;
    if (!threadIdx.x)
      f.prefix[0] = 0;
    for (int w = threadIdx.x; w < n; w += threadsPerGroup)
      base[w] = !f.load ? 0 : phase ? max(f.load[w], f.workers[n + w]) : f.load[w];
    sync();
    for (int a = threadIdx.x; a < active; a += threadsPerGroup) {
      auto r = prices(l, price, a);
      int e = scratch[a];
      unsigned seed = l.prefix * price.page(variant(l, offsets[e + 1] - offsets[e]), true);
      f.prefix[a + 1] = r.before(r.blocks * l.rows) - seed;
      if (merged && a < otherActive) {
        auto q = prices(other, peer, a);
        f.prefix[a + 1] += q.before(q.blocks * q.rows);
      }
      if (l.prefix && f.load)
        atomicAdd(base + d.prefixWorker(e), seed + price.command);
    }
    sync();
    f.scan<false>(f.prefix + 1, active, UINT32_MAX);
    unsigned total = f.prefix[active], level = f.load ? f.level(base, n, total) : 0;
    if (!threadIdx.x) {
      f.summary[2 * phase] = level;
      f.summary[2 * phase + 1] = total;
      f.position[0] = 0;
      out[0] = 0;
      if (merged)
        second[0] = 0;
    }
    for (int w = threadIdx.x; w < n; w += threadsPerGroup)
      f.position[w + 1] = f.load ? level - min(level, base[w]) : uint64_t(total) * (w + 1) / n;
    sync();
    if (f.load)
      f.scan<false>(f.position + 1, n, total);
    for (int w = threadIdx.x + 1; w <= n; w += threadsPerGroup) {
      int ch = w % l.groups ? 0 : w % (l.groups * l.cluster) ? 1 : 2;
      unsigned sigma = ch == 0 ? l.ctaSnap : ch == 1 ? l.clusterSnap : l.globalSnap;
      auto b = locate(l, price, f.prefix, f.position[w], sigma, other, peer, merged, otherActive);
      if (merged)
        second[w] = b.other;
      out[w] = b.page;
      f.position[w] = b.cost;
      finish[w - 1] = f.load && b.cut ? f.cut[ch] : 0;
    }
    sync();
    f.scan<true>(reinterpret_cast<unsigned *>(out) + 1, n, UINT32_MAX);
    if (merged)
      f.scan<true>(reinterpret_cast<unsigned *>(second) + 1, n, UINT32_MAX);
    f.scan<true>(f.position + 1, n, UINT32_MAX);
    for (int w = threadIdx.x; w < n; w += threadsPerGroup) {
      unsigned extra =
          (out[w + 1] > out[w] || (merged && second[w + 1] > second[w])) ? finish[w] : 0;
      finish[w] = base[w] + (f.position[w + 1] - f.position[w]) + extra;
    }
    sync();
  }

  // Materialize once for queue publication and all partial transfers.
  __device__ __forceinline__ void partition(Line l, int grid, int *out) const {
    auto d = Division{l, blocks, grid, ends, active}.workers();
    for (int w = threadIdx.x; w <= grid * d.line.groups; w += threadsPerGroup)
      out[w] = d.boundary(w);
  }
  // One warp owns each stream. First intersect expert ranges, then publish
  // consecutive runs in lane order. Queue scans also skip absent fills.
  template <class Publish>
  __device__ __forceinline__ void segment(Line l, int priorRows, int rank, int grid, int wg,
                                          const int *boundaries, Publish &publish, int only = -1,
                                          bool *carry = nullptr) const {
    int pair = l.pair, partner = wg % pair;
    Division d = Division{l, blocks, grid, ends, active, boundaries}.workers();
    l = d.line;
    int worker = rank * l.groups + wg / pair;
    int begin = d.split(worker), end = d.split(worker + 1);
    int lane = threadIdx.x % warpSize;
    bool phase = carry && *carry;
    int stopAt = only < 0 ? active : only + 1;
    for (int first = max(only, 0); first < stopAt && (l.prefix || begin < end); first += warpSize) {
      int a = first + lane;
      int id = a < active ? scratch[a] : 0;
      int start = a && a < active ? blockEnds[a - 1] : 0;
      int stop = a < active ? blockEnds[a] : 0;
      int from = start * l.rows * l.pages - a * l.prefix,
          to = stop * l.rows * l.pages - (a + 1) * l.prefix;
      bool seedHere = l.prefix && d.prefixWorker(id) == worker;
      unsigned overlap = __ballot_sync(
          fullWarpMask, a < stopAt && (seedHere || (begin < to && end > from && begin < end)));
      while (overlap) {
        int src = __ffs(overlap) - 1;
        overlap &= overlap - 1;
        int e = __shfl_sync(fullWarpMask, id, src);
        int base = __shfl_sync(fullWarpMask, from, src);
        int limit = __shfl_sync(fullWarpMask, to, src);
        int nb = __shfl_sync(fullWarpMask, stop - start, src);
        int count = offsets[e + 1] - offsets[e];
        int low = max(begin, base), high = min(end, limit);
        if (l.prefix && d.prefixWorker(e) == worker) {
          auto cmd = seed(l, e);
          cmd.target = d.owner(base + l.pages - l.prefix) * pair + partner;
          cmd.row = partner;
          if (l.resident) {
            cmd.flags |= l1::ActRelease | (phase ? l1::ActPhase : 0);
            phase = !phase;
          }
          publish.batch(wg, cmd, !lane);
        }
        if (low >= high)
          continue;
        uint32_t event = l.event + e;
        l1::Command cmd{};
        cmd.line = l.id;
        cmd.expert = e;
        cmd.wait = priorRows ? event : kNoEvent;
        cmd.target = priorRows * nb;
        cmd.notify = kNoEvent;
        if (priorRows) {
          cmd.opcode = l.wait;
          publish.batch(wg, cmd, !lane);
        }
        cmd.opcode = l.run;

        int origin = base - l.prefix;
        int firstRow = (low - origin) / l.pages;
        int lastRow = (high - origin + l.pages - 1) / l.pages;
        auto block = [&](int i) { return l.temporal ? (i / l.pair) % nb : i / l.rows; };
        for (int t = firstRow; t < lastRow; t += warpSize * l.pair) {
          int i = t + lane * l.pair;
          bool live = i < lastRow;
          int rowBase = origin + i * l.pages;
          int left = max(low, rowBase), right = min(high, rowBase + l.pages);
          cmd.page = left - rowBase;
          cmd.pages = right - left;
          cmd.flags = (!cmd.page ? l1::First : 0) | (right == rowBase + l.pages ? l1::Last : 0) |
                      (l.prefix && !i ? l1::Head : 0) | (nb > 1 ? l1::Reuse : 0);
          cmd.notify = !priorRows && (cmd.flags & l1::Last) ? event : kNoEvent;
          cmd.row = l.temporal ? i / l.pair / nb * l.pair + i % l.pair : i % l.rows;
          cmd.row = cmd.row * pair + partner;
          cmd.block = block(i);
          int offset = cmd.block * l.maxN;
          cmd.offset = offsets[e] + offset;
          cmd.len = live ? min(count - offset, l.maxN) : 1;
          cmd.variant = variant(l, l.fit ? cmd.len : count);
          if (l.resident) {
            bool release = live && (i + l.pair >= lastRow || block(i + l.pair) != cmd.block);
            unsigned releases = __ballot_sync(fullWarpMask, release);
            if (i > firstRow && block(i - l.pair) == cmd.block)
              cmd.flags |= l1::ActReuse;
            if (release)
              cmd.flags |= l1::ActRelease;
            if (phase ^ (__popc(releases & l0::lanemask_lt()) & 1))
              cmd.flags |= l1::ActPhase;
            phase ^= __popc(releases) & 1;
          }
          publish.batch(wg, cmd, live);
        }
      }
    }
    if (carry)
      *carry = phase;
  }
  template <class Publish>
  __device__ __forceinline__ void
  emit(Line up, Line down, int rank, int grid, int *boundaries, Publish &publish, Waterfill f = {},
       Prices a = {}, Prices b = {}, bool merged = false, const unsigned *pool = nullptr) const {
    auto *second = boundaries + grid * (up.groups / up.pair) + 1;
    auto head = [&](int n) {
      auto result = *this;
      result.active = n;
      result.blocks = n ? blockEnds[n - 1] : 0;
      return result;
    };
    auto u = head(pool ? pool[1] : active), v = head(pool ? pool[2] : active);
    if (f.load || merged) {
      u.balance(up, grid, boundaries, a, f, 0, down, b, merged ? second : nullptr, v.active);
      if (!merged)
        v.balance(down, grid, second, b, f, 1, up, a, nullptr, 0);
    } else {
      u.partition(up, grid, boundaries);
      v.partition(down, grid, second);
    }
    sync();
    int wg = threadIdx.x / warpSize;
    if (wg < up.groups) {
      bool upPhase = false, downPhase = false;
      for (int i = 0; i < (merged ? u.active : 1); ++i) {
        u.segment(up, 0, rank, grid, wg, boundaries, publish, merged ? i : -1, &upPhase);
        if (!merged || i < v.active)
          v.segment(down, up.rows, rank, grid, wg, second, publish, merged ? i : -1, &downPhase);
      }
      l1::Command end{};
      end.opcode = up.finish;
      publish.batch(wg, end, threadIdx.x % warpSize == 0);
    }
  }
};
} // namespace jq::l2::ctrl
