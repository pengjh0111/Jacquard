#pragma once
#include "jq/common/types.cuh"
#include "jq/l0/bulk.cuh"

namespace jq::l2::ctrl {
using Cost = uint64_t;
enum class Strategy : unsigned char {
  stream,
  outer,
  resident,
  packed,
  shareWeight,
  shareActivation
};

struct Variant {
  unsigned short width;
  unsigned char states;
  Strategy strategy;
  unsigned pageCost[2], fixed[2];
  unsigned tokenRows;
  __device__ unsigned span(unsigned p) const {
    return tokenRows ? tokenRows / 64 : (p ? 1 : states);
  }
};
struct Shape {
  unsigned rows[2], pages[2];
};
struct Part {
  unsigned index, target;
};

struct PhasePair {
  unsigned v[2];
  __device__ PhasePair operator+(PhasePair rhs) const {
    return {{v[0] + rhs.v[0], v[1] + rhs.v[1]}};
  }
};

struct Prefix {
  PhasePair cost, leases;
  unsigned tokens;
};

struct PhaseConfig {
  const Variant *byCount;
  const unsigned *loads;
  Shape shape;
  unsigned experts, workers, target, minimum, maxParts, sigma, phi;
  unsigned sharedRows, sharedPages, sharedWidth, valid;
  unsigned partitions = 0;
  unsigned readParts = 0;
};

struct UnitCuts {
  unsigned pages, blocks, units, pageCost, price, parts, group;
  __device__ unsigned leases() const {
    return (units / group + unsigned(units % group != 0)) * parts;
  }
  __device__ unsigned point(unsigned part) const { return part * pages / parts; }
  __device__ unsigned first(unsigned local) const { return local / parts * group; }
  __device__ unsigned end(unsigned local) const { return min(first(local) + group, units); }
  __device__ unsigned offset(unsigned local) const {
    return min(first(local), units) * price + point(local % parts) * pageCost;
  }
};
struct TileChoice {
  unsigned short width;
  unsigned char states;
  Strategy strategy;
  unsigned tokenRows;
  __device__ bool paired() const {
    return strategy == Strategy::shareWeight || strategy == Strategy::shareActivation;
  }
  __device__ unsigned code() const {
    if (strategy == Strategy::shareWeight)
      return 160 + width / 16;
    if (strategy == Strategy::shareActivation)
      return 192 + width / 8;
    return tokenRows ? 128 + tokenRows / 64 : width / 8 + (states - 1) * 64;
  }
};
struct Lease {
  unsigned id, owner, projection, expert, begin, end, page, stop, blocks, cost;
  Part part;
  TileChoice variant;
  unsigned block, rows, pages, count, offset;
};
struct PhaseRange {
  unsigned first, end;
};

template <unsigned E, unsigned W, unsigned Threads> struct PhaseStorage {
  static_assert(Threads % warpSize == 0);
  static constexpr unsigned warps = Threads / warpSize;
  Prefix prefix[E + 1];
  PhasePair limits[W], scratch[warps], goals;
  unsigned counts[E];
};
struct Bootstrap {
  PhaseConfig params;
  Prefix *prefix;
  PhasePair *limits, *scratch, *goalPtr;
  unsigned *counts;
  unsigned E, W, Threads, warps;
  template <unsigned A, unsigned B, unsigned C>
  __device__ Bootstrap(PhaseStorage<A, B, C> &mem, PhaseConfig config)
      : params(config), prefix(mem.prefix), limits(mem.limits), scratch(mem.scratch),
        goalPtr(&mem.goals), counts(mem.counts), E(A), W(B), Threads(C), warps(C / warpSize) {}
  struct Prefetch {
    const char *base;
    unsigned bytes;
    __device__ void issue() const {
      if (bytes)
        l0::prefetch_l2(base, bytes);
    }
  };
  __device__ static unsigned ceilDiv(unsigned x, unsigned y) {
    return x / y + unsigned(x % y != 0);
  }
  __device__ static unsigned q16(unsigned a, unsigned b) {
    return (a * b >> 16) | (__umulhi(a, b) << 16);
  }
  __device__ static UnitCuts cuts(const PhaseConfig &c, unsigned p, const Variant &v,
                                  unsigned count, unsigned target) {
    unsigned pages = c.shape.pages[p], blocks = ceilDiv(count, v.width);
    unsigned units = (c.shape.rows[p] / v.span(p)) * blocks;
    unsigned unit = pages * v.pageCost[p] + v.fixed[p];
    // A bound read domain fixes the Down partition. Shared rows do not use cuts().
    if (p && c.readParts)
      return {pages,
              blocks,
              units,
              v.pageCost[p],
              unit,
              c.readParts,
              c.readParts == 1 ? max(1u, target / unit) : 1u};
    unsigned parts = min(min(c.maxParts, pages), ceilDiv(unit, target));
    unsigned exclude = q16(unit, c.sigma) + unsigned((unit * c.sigma & 0xffffu) != 0);
    // Equal page cuts are identical for every row and token block. Snap
    // short edge pieces to the unit boundary before numbering parts.
    while (parts > 1 && (pages / parts) * v.pageCost[p] < exclude)
      --parts;
    return {pages, blocks, units, v.pageCost[p], unit, parts, max(1u, target / unit)};
  }

  // Each thread owns a contiguous range, including when W exceeds Threads.
  template <bool Maximum = false, bool Saturate = false>
  __device__ PhasePair scan(PhasePair x, PhasePair &total) {
    unsigned lane = threadIdx.x % warpSize, warp = threadIdx.x / warpSize;
    auto combine = [](unsigned a, unsigned b) {
      return Maximum ? max(a, b) : a + (Saturate ? min(~a, b) : b);
    };
    auto input = x;
#pragma unroll
    for (unsigned d = 1; d < warpSize; d *= 2) {
#pragma unroll
      for (unsigned p = 0; p < 2; ++p) {
        unsigned y = __shfl_up_sync(fullWarpMask, x.v[p], d);
        if (lane >= d)
          x.v[p] = combine(x.v[p], y);
      }
    }
    if (lane == warpSize - 1)
      scratch[warp] = x;
    if constexpr (Saturate) {
      for (unsigned p = 0; p < 2; ++p) {
        unsigned prev = __shfl_up_sync(fullWarpMask, x.v[p], 1);
        x.v[p] = lane ? prev : 0;
      }
      input = {};
    }
    __syncthreads();
    total = {};
#pragma unroll
    for (unsigned i = 0; i < warps; ++i) {
#pragma unroll
      for (unsigned p = 0; p < 2; ++p) {
        unsigned z = scratch[i].v[p];
        total.v[p] = combine(total.v[p], z);
        if (i < warp)
          x.v[p] = combine(x.v[p], z);
      }
    }
    __syncthreads();
    return {{x.v[0] - input.v[0], x.v[1] - input.v[1]}};
  }
  __device__ unsigned sharedCount(const PhaseConfig &c, unsigned p) const {
    if (!c.sharedRows)
      return 0;
    return ceilDiv(c.valid, c.sharedWidth) * (p ? c.shape.rows[1] : c.sharedRows);
  }
  __device__ unsigned base(const PhaseConfig &c, unsigned p) const {
    return p ? sharedCount(c, 0) + prefix[E].leases.v[0] : 0;
  }
  __device__ unsigned routed(const PhaseConfig &c, unsigned p) const {
    return base(c, p) + sharedCount(c, p);
  }
  __device__ unsigned assigned(const PhaseConfig &c, unsigned p) const {
    unsigned n = prefix[E].leases.v[p];
    return n - q16(n, c.phi);
  }
  __device__ unsigned size(const PhaseConfig &c) const {
    return routed(c, 1) + prefix[E].leases.v[1];
  }
  __device__ unsigned sharedPrice(const PhaseConfig &c, unsigned p) const {
    const auto &v = c.byCount[c.valid];
    return (p ? c.sharedPages : c.shape.pages[0]) * v.pageCost[p] + v.fixed[p];
  }
  __device__ unsigned load(const PhaseConfig &c, unsigned p, unsigned w) const {
    unsigned x = c.loads[2 * w + p];
    if (c.sharedRows) {
      unsigned n = sharedCount(c, p);
      x += (n / W + unsigned(w < n % W)) * sharedPrice(c, p);
    }
    return x;
  }
  // Equal base loads cancel. Round-robin assigns one extra static unit
  // to the first r workers. Fill the other workers to that breakpoint first.
  __device__ static unsigned limit(unsigned total, unsigned workers, unsigned r, unsigned delta,
                                   unsigned end) {
    unsigned m = workers - r, h;
    if (!r || !delta)
      return min(Cost(total), Cost(end) * ceilDiv(total, workers));
    Cost threshold = Cost(m) * delta;
    if (total < threshold)
      h = ceilDiv(total, m);
    else
      h = delta + ceilDiv(total - unsigned(threshold), workers);
    unsigned high = min(end, r);
    return min(Cost(total), Cost(high) * (h - min(h, delta)) + Cost(end - high) * h);
  }
  __device__ __noinline__ void build(const PhaseConfig &c, const unsigned *routeCounts) {
    unsigned t = threadIdx.x;
    unsigned per = (E + Threads - 1) / Threads;
    unsigned begin = t * per, end = min(begin + per, E);
    PhasePair sum{};
    unsigned tokens = 0;
    if (!t)
      prefix[0] = {};
    for (unsigned e = begin; e < end; ++e) {
      unsigned n = counts[e] = routeCounts[e];
      tokens += n;
      if (!n)
        continue;
      const auto &v = c.byCount[n];
#pragma unroll
      for (unsigned p = 0; p < 2; ++p) {
        auto u = cuts(c, p, v, n, c.target);
        sum.v[p] += u.units * u.price;
      }
    }
    PhasePair total;
#ifdef JQ_KERNEL_TIMING
    timing::cta(2);
#endif
    auto cost = scan(sum, total);
#ifdef JQ_KERNEL_TIMING
    timing::cta(3);
#endif
    PhasePair goal;
    for (unsigned p = 0; p < 2; ++p)
      goal.v[p] = max(
          1u, min(c.target, ceilDiv(total.v[p], (c.partitions ? c.partitions : W) * c.minimum)));
    if (!t)
      *goalPtr = goal;
    PhasePair ignored;
#ifdef JQ_KERNEL_TIMING
    timing::cta(4);
#endif
    unsigned before = scan({{tokens, 0}}, ignored).v[0];
#ifdef JQ_KERNEL_TIMING
    timing::cta(5);
#endif
    PhasePair leases{};
    for (unsigned e = begin; e < end; ++e) {
      unsigned n = counts[e];
      if (n) {
        const auto &v = c.byCount[n];
#pragma unroll
        for (unsigned p = 0; p < 2; ++p) {
          auto u = cuts(c, p, v, n, goal.v[p]);
          cost.v[p] += u.units * u.price;
          leases.v[p] += u.leases();
        }
      }
      before += n;
      prefix[e + 1] = {cost, leases, before};
    }
#ifdef JQ_KERNEL_TIMING
    timing::cta(6);
#endif
    auto shift = scan(leases, ignored);
#ifdef JQ_KERNEL_TIMING
    timing::cta(7);
#endif
    for (unsigned e = begin; e < end; ++e)
      prefix[e + 1].leases = prefix[e + 1].leases + shift;
    unsigned chunk = (W + Threads - 1) / Threads;
    unsigned lo = t * chunk, hi = min(lo + chunk, W);
    bool different = false;
    for (unsigned j = lo; j < hi; ++j)
      for (unsigned p = 0; p < 2; ++p)
        different |= c.loads[2 * j + p] != c.loads[p];
    if (!__syncthreads_or(different)) {
      for (unsigned j = lo; j < hi; ++j)
        for (unsigned p = 0; p < 2; ++p) {
          unsigned r = sharedCount(c, p) % W;
          limits[j].v[p] = limit(total.v[p], W, r, r ? sharedPrice(c, p) : 0, j + 1);
        }
      __syncthreads();
      return;
    }
    for (unsigned j = lo; j < hi; ++j)
      limits[j] = {{load(c, 0, j), load(c, 1, j)}};
    __syncthreads();
#ifdef JQ_KERNEL_TIMING
    timing::cta(8);
#endif
    PhasePair level{};
    for (unsigned j = lo; j < hi; ++j) {
#pragma unroll
      for (unsigned p = 0; p < 2; ++p) {
        unsigned a = limits[j].v[p];
        Cost f = 0;
        for (unsigned s = 0; s < W; ++s) {
          unsigned b = limits[s].v[p];
          f += a - min(a, b);
        }
        // Below the active breakpoint the tangent overestimates the
        // solution. Select the largest admissible breakpoint first.
        if (f <= total.v[p])
          level.v[p] = max(level.v[p], a);
      }
    }
    PhasePair best, increment;
#ifdef JQ_KERNEL_TIMING
    timing::cta(9);
#endif
    scan<true>(level, best);
#ifdef JQ_KERNEL_TIMING
    timing::cta(10);
#endif
#pragma unroll
    for (unsigned p = 0; p < 2; ++p) {
      unsigned f = 0, n = 0, a = best.v[p];
      for (unsigned s = 0; s < W; ++s) {
        unsigned b = limits[s].v[p];
        f += a - min(a, b);
        n += b <= a;
      }
      increment.v[p] = ceilDiv(total.v[p] - f, n);
    }
    // Subtract the breakpoint before adding the residual. A large
    // common static load cannot overflow the absolute water level.
    auto capacity = [&](unsigned j, unsigned p) {
      auto a = best.v[p], b = limits[j].v[p], d = increment.v[p];
      return b <= a ? (a - b) + d : d - min(d, b - a);
    };
    PhasePair cap{};
    for (unsigned j = lo; j < hi; ++j)
      for (unsigned p = 0; p < 2; ++p)
        cap.v[p] += min(~cap.v[p], capacity(j, p));
#ifdef JQ_KERNEL_TIMING
    timing::cta(11);
#endif
    auto pos = scan<false, true>(cap, ignored);
#ifdef JQ_KERNEL_TIMING
    timing::cta(12);
#endif
    for (unsigned j = lo; j < hi; ++j) {
      for (unsigned p = 0; p < 2; ++p) {
        pos.v[p] += min(~pos.v[p], capacity(j, p));
        limits[j].v[p] = min(pos.v[p], total.v[p]);
      }
    }
    __syncthreads();
  }
  __device__ unsigned expertFor(unsigned p, unsigned id) const {
    unsigned l = 0, r = E;
    while (l < r) {
      unsigned m = l + (r - l) / 2;
      if (prefix[m + 1].leases.v[p] <= id)
        l = m + 1;
      else
        r = m;
    }
    return l;
  }
  __device__ unsigned boundary(const PhaseConfig &c, unsigned p, unsigned w) const {
    if (!w)
      return routed(c, p);
    unsigned price = limits[w - 1].v[p], l = 0, r = E;
    while (l < r) {
      unsigned m = l + (r - l) / 2;
      if (prefix[m + 1].cost.v[p] <= price)
        l = m + 1;
      else
        r = m;
    }
    unsigned e = l;
    if (e == E)
      return routed(c, p) + assigned(c, p);
    auto u = cuts(c, p, c.byCount[counts[e]], counts[e], goalPtr->v[p]);
    unsigned delta = price - prefix[e].cost.v[p];
    unsigned local = delta / u.price / u.group * u.parts;
    while (local < u.leases() && u.offset(local) < delta)
      ++local;
    return routed(c, p) + min(assigned(c, p), prefix[e].leases.v[p] + local);
  }
  __device__ PhaseRange interval(const PhaseConfig &c, unsigned p, unsigned w) const {
    return {boundary(c, p, w), boundary(c, p, w + 1)};
  }
  __device__ unsigned price(unsigned p, unsigned id) const {
    auto &c = params;
    unsigned rel = id - routed(c, p);
    auto e = expertFor(p, rel);
    if (e == E)
      return prefix[E].cost.v[p];
    auto u = cuts(c, p, c.byCount[counts[e]], counts[e], goalPtr->v[p]);
    return prefix[e].cost.v[p] + u.offset(rel - prefix[e].leases.v[p]);
  }
  __device__ Cost forecast(unsigned w) const {
    Cost total = 0;
#pragma unroll
    for (unsigned p = 0; p < 2; ++p) {
      auto a = interval(params, p, w);
      total += Cost(price(p, a.end) - price(p, a.first)) +
               (load(params, p, w) - params.loads[2 * w + p]);
    }
    return total;
  }
  __device__ unsigned total() const { return size(params); }
  __device__ unsigned tokens() const { return prefix[E].tokens; }
  __device__ unsigned offset(unsigned e) const { return e == E ? 0 : prefix[e].tokens; }
  __device__ unsigned hOffset(unsigned e) const { return e == E ? tokens() : offset(e); }
  __device__ unsigned hTarget(unsigned e) const {
    return e == E ? params.sharedRows : params.shape.rows[0] / params.byCount[counts[e]].span(0);
  }
  __device__ void locate(Lease &l, unsigned unit) const {
    l.block = unit % l.blocks;
    l.rows =
        l.projection ? params.shape.rows[1] / max(1u, l.variant.tokenRows / 64) : hTarget(l.expert);
    bool shared = l.expert == E;
    l.pages = shared && l.projection ? params.sharedPages : params.shape.pages[l.projection];
    unsigned count = shared ? params.valid : counts[l.expert];
    unsigned pos = l.block * l.variant.width;
    l.count = min(count - pos, unsigned(l.variant.width));
    l.offset = offset(l.expert) + pos;
  }
  template <bool Owned = false> __device__ Lease create(unsigned id, unsigned owner = 0) const {
    const auto &c = params;
    unsigned p = id >= sharedCount(c, 0) && id >= base(c, 1);
    unsigned local = id - base(c, p);
    if (local < sharedCount(c, p)) {
      auto &service = c.byCount[c.valid];
      TileChoice v{static_cast<unsigned short>(c.sharedWidth), 1, Strategy::stream};
      unsigned pages = p ? c.sharedPages : c.shape.pages[p];
      Lease result{id,
                   local % W,
                   p,
                   E,
                   local,
                   local + 1,
                   0,
                   pages,
                   ceilDiv(c.valid, c.sharedWidth),
                   pages * service.pageCost[p] + service.fixed[p],
                   {0, 1},
                   v};
      locate(result, local);
      return result;
    }
    unsigned i = id - routed(c, p), e = expertFor(p, i);
    auto &variant = c.byCount[counts[e]];
    auto u = cuts(c, p, variant, counts[e], goalPtr->v[p]);
    local = i - prefix[e].leases.v[p];
    unsigned start = u.offset(local);
    unsigned price = prefix[e].cost.v[p] + start;
    unsigned l = owner;
    if constexpr (!Owned) {
      l = i >= assigned(c, p) ? W : 0;
      unsigned r = W;
      while (l < r) {
        unsigned m = l + (r - l) / 2;
        if (limits[m].v[p] <= price)
          l = m + 1;
        else
          r = m;
      }
    }
    unsigned part = local % u.parts;
    TileChoice v{variant.width, variant.states, variant.strategy, variant.tokenRows};
    if (p) {
      v.states = 1;
      if (v.strategy != Strategy::shareWeight)
        v.strategy = Strategy::stream;
    }
    Lease result{id,
                 l,
                 p,
                 e,
                 u.first(local),
                 u.end(local),
                 u.point(part),
                 u.point(part + 1),
                 u.blocks,
                 u.offset(local + 1) - start,
                 {part, u.parts},
                 v};
    locate(result, result.begin);
    return result;
  }
};
} // namespace jq::l2::ctrl
