#pragma once
#include "jq/common/types.cuh"
#include "jq/l0/bulk.cuh"

namespace jq::l2::ctrl {
using Cost = unsigned long long;
enum class Strategy : unsigned char { stream, outer, resident, permute };

struct Variant {
  unsigned short width;
  unsigned char states;
  Strategy strategy;
  unsigned pageCost[2], fixed[2];
};
struct Shape {
  unsigned rows[2], pages[2];
};
struct BootstrapParams {
  const Variant *byCount;
  const unsigned *load;
  Shape shape;
  unsigned experts, workers, target, sigma, phi;
};
struct LinePrefix {
  Cost cost;
  unsigned leases, tokens;
};
struct Lease {
  unsigned id, owner, projection, expert, block, local;
  unsigned begin, end, rows, pages, count, offset;
  Cost cost;
  Variant variant;
};
struct Part {
  unsigned index, target;
};

// Prefix entries are inclusive. Each block of an expert has identical
// boundaries even if the last block is only partially populated.
struct BlockCuts {
  unsigned rows, pages, pageCost, fixed, target, sigma;
  __device__ Cost rowPrice() const { return Cost(pages) * pageCost + fixed; }
  __device__ Cost price(unsigned point) const {
    return Cost(point) * pageCost + Cost(point / pages) * fixed;
  }
  // In cost coordinates the fixed term belongs to the final page.
  // Locate a tentative boundary, then test distance to the adjacent rows.
  __device__ unsigned snap(Cost pos) const {
    Cost unit = rowPrice();
    if (pos >= rows * unit)
      return rows * pages;
    unsigned row = pos / unit;
    Cost rem = pos % unit;
    unsigned k = min(Cost(pages), (rem + pageCost - 1) / pageCost);
    if (k == pages)
      return (row + 1) * pages;
    Cost left = Cost(k) * pageCost, right = unit - left;
    if ((min(left, right) << 16) < Cost(sigma) * unit)
      k = left < right ? 0 : pages;
    return row * pages + k;
  }
  // A target shorter than one row can snap many consecutive cuts onto
  // the same edge. Index only strict interior cuts, once for all rows.
  __device__ unsigned firstInterior() const {
    Cost excluded = (Cost(sigma) * rowPrice() + 65535) >> 16;
    excluded = min(excluded, (rowPrice() + 1) / 2);
    return max(1u, unsigned((excluded ? excluded - 1 : 0) / pageCost * pageCost / step() + 1));
  }
  __device__ unsigned perRow() const {
    Cost excluded = (Cost(sigma) * rowPrice() + 65535) >> 16;
    if (excluded * 2 > rowPrice())
      return 1;
    Cost last = min(Cost(pages - 1), (rowPrice() - excluded) / pageCost);

    unsigned end = last * pageCost / step() + 1;
    auto first = firstInterior();
    return 1 + end - min(first, end);
  }
  __device__ Cost step() const { return max(target, pageCost); }
  __device__ unsigned count() const {
    if (step() < rowPrice())
      return rows * perRow();
    Cost n = (rows * rowPrice() - 1) / step();
    if (n && snap(n * step()) == rows * pages)
      --n;
    return unsigned(n) + 1;
  }
  __device__ unsigned point(unsigned i) const {
    if (step() >= rowPrice())
      return i == count() ? rows * pages : snap(i * step());
    unsigned per = perRow(), row = i / per, part = i % per;
    return row * pages + (part ? snap((firstInterior() + part - 1) * step()) : 0);
  }
  __device__ Part parts(unsigned row, unsigned local) const {
    if (step() < rowPrice()) {
      auto per = perRow();
      return {local % per, per};
    }
    unsigned edge = (row + 1) * rowPrice() / step();
    bool cut = edge && point(edge) > row * pages && point(edge) < (row + 1) * pages;
    if (!cut)
      return {0, 1};
    return {unsigned(local == edge), 2};
  }
};

struct Bootstrap {
  BootstrapParams params;
  const unsigned *counts;
  LinePrefix *lines;
  Cost *limits;
  Cost *scratch;
  unsigned sharedRows = 0, sharedPages = 0, valid = 0, sharedWidth = 0;
  __device__ unsigned staticCount() const {
    return sharedRows
               ? ((valid + sharedWidth - 1) / sharedWidth) * (sharedRows + params.shape.rows[1])
               : 0;
  }
  __device__ Lease create(unsigned id) const {
    unsigned size = staticCount();
    if (id >= size) {
      auto lease = describe(id - size);
      lease.id = id;
      return lease;
    }
    unsigned blocks = (valid + sharedWidth - 1) / sharedWidth;
    unsigned down = id >= blocks * sharedRows;
    auto local = id - down * blocks * sharedRows;
    auto rows = down ? params.shape.rows[1] : sharedRows;
    auto pages = down ? sharedPages : params.shape.pages[0];
    auto block = local / rows, row = local % rows;
    auto v = params.byCount[valid];
    v.width = sharedWidth;
    v.strategy = Strategy::stream;
    v.states = 1;
    unsigned offset = block * sharedWidth;
    auto cost =
        Cost(pages) * (down ? v.pageCost[1] : v.pageCost[0]) + (down ? v.fixed[1] : v.fixed[0]);
    return {id,
            id % params.workers,
            down,
            params.experts,
            block,
            row,
            row * pages,
            (row + 1) * pages,
            rows,
            pages,
            min(valid - offset, sharedWidth),
            offset,
            cost,
            v};
  }

  struct Prefetch {
    const char *base;
    unsigned bytes;
    __device__ void issue() const {
      if (bytes)
        l0::prefetch_l2(base, bytes);
    }
  };
  __device__ BlockCuts cuts(unsigned projection, Variant v) const {
    auto m = params.shape;
    return {(projection ? m.rows[1] : m.rows[0]) / (projection ? 1 : v.states),
            (projection ? m.pages[1] : m.pages[0]),
            (projection ? v.pageCost[1] : v.pageCost[0]),
            (projection ? v.fixed[1] : v.fixed[0]),
            params.target,
            params.sigma};
  }
  // All warp leaders exchange their totals in one shared array.
  __device__ Cost scan(Cost value, Cost &total) const {
    unsigned lane = threadIdx.x % warpSize, warp = threadIdx.x / warpSize;
    for (int d = 1; d < warpSize; d *= 2) {
      auto x = __shfl_up_sync(fullWarpMask, value, d);
      if (lane >= d)
        value += x;
    }
    if (lane == warpSize - 1)
      scratch[warp] = value;
    __syncthreads();
    total = 0;
    for (unsigned i = 0; i < blockDim.x / warpSize; ++i) {
      auto x = scratch[i];
      if (i < warp)
        value += x;
      total += x;
    }
    __syncthreads();
    return value;
  }

  __device__ unsigned lineFor(unsigned id) const {
    unsigned lo = 0, hi = params.experts * 2;
    while (lo < hi) {
      unsigned mid = lo + (hi - lo) / 2;
      if (lines[mid].leases <= id)
        lo = mid + 1;
      else
        hi = mid;
    }
    return lo;
  }
  __device__ unsigned assigned() const {
    auto n = lines[2 * params.experts - 1].leases;
    return n - unsigned((Cost(n) * params.phi) >> 16);
  }
  __device__ Cost start(unsigned id) const {
    auto i = lineFor(id);
    if (i == 2 * params.experts)
      return lines[i - 1].cost;
    unsigned p = i / params.experts, e = i % params.experts;
    auto prev = i ? lines[i - 1] : LinePrefix{};
    auto c = cuts(p, params.byCount[counts[e]]);
    unsigned rel = id - prev.leases, n = c.count();
    return prev.cost + (rel / n) * c.rows * c.rowPrice() + c.price(c.point(rel % n));
  }

  __device__ Cost staticLoad(unsigned worker) const {
    Cost load = 0;
    if (sharedRows && worker < params.workers) {
      auto owned = [&](unsigned n) { return (n + params.workers - 1 - worker) / params.workers; };
      auto v = params.byCount[valid];
      auto up = owned(sharedRows * ((valid + sharedWidth - 1) / sharedWidth));
      auto down = owned(staticCount()) - up;
      load += up * (Cost(params.shape.pages[0]) * v.pageCost[0] + v.fixed[0]);
      load += down * (Cost(sharedPages) * v.pageCost[1] + v.fixed[1]);
    }
    return load;
  }
  __device__ Cost forecast(unsigned worker, unsigned first, unsigned end) const {
    return start(end) - start(first) + staticLoad(worker);
  }
  __device__ void build() const {
    LinePrefix carry{};
    for (unsigned base = 0; base < 2 * params.experts; base += blockDim.x) {
      unsigned i = base + threadIdx.x;
      unsigned e = i % params.experts, p = i / params.experts;
      unsigned count = i < 2 * params.experts ? counts[e] : 0;
      Cost price = 0, leases = 0;
      if (count) {
        auto v = params.byCount[count];
        unsigned blocks = (count + v.width - 1) / v.width;
        auto c = cuts(p, v);
        price = Cost(blocks) * c.rows * c.rowPrice();
        leases = Cost(blocks) * c.count();
      }
      Cost a, b, t;
      auto cost = scan(price, a);
      auto size = scan(leases, b);
      auto tokens = scan(p == 0 ? count : 0, t);
      if (i < 2 * params.experts)
        lines[i] = {carry.cost + cost, carry.leases + unsigned(size),
                    carry.tokens + unsigned(tokens)};
      carry.cost += a;
      carry.leases += b;
      carry.tokens += t;
    }
    __syncthreads();
    Cost total = start(assigned());
    Cost load = threadIdx.x < params.workers ? params.load[threadIdx.x] : 0;
    load += staticLoad(threadIdx.x);
    // A worker whose initial load exceeds the mean cannot receive
    // work. Remove those workers and recompute the mean on the rest.
    bool active = threadIdx.x < params.workers;
    Cost previous = params.workers + 1, level = 0;
    while (true) {
      Cost activeCount, base;
      scan(active, activeCount);
      if (!activeCount || activeCount == previous)
        break;
      scan(active ? load : 0, base);
      level = (total + base + activeCount - 1) / activeCount;
      previous = activeCount;
      active &= load < level;
    }
    Cost offered;
    auto prefix = scan(level - min(level, load), offered);
    if (threadIdx.x < params.workers)
      limits[threadIdx.x] = min(prefix, total);
    __syncthreads();
  }
  __device__ unsigned owner(Cost pos) const {
    unsigned lo = 0, hi = params.workers;
    while (lo < hi) {
      unsigned mid = lo + (hi - lo) / 2;
      if (limits[mid] <= pos)
        lo = mid + 1;
      else
        hi = mid;
    }
    return lo;
  }
  // Locate one worker's first lease by the expert cost prefix and
  // then by the local cuts. Empty expert intervals have equal endpoints.
  __device__ unsigned boundary(unsigned worker) const {
    if (!worker)
      return 0;
    Cost cost = limits[worker - 1];
    unsigned lo = 0, hi = 2 * params.experts;
    while (lo < hi) {
      unsigned mid = lo + (hi - lo) / 2;
      if (lines[mid].cost <= cost)
        lo = mid + 1;
      else
        hi = mid;
    }
    if (lo == 2 * params.experts)
      return assigned();
    LinePrefix prev = lo ? lines[lo - 1] : LinePrefix{};
    auto c = cuts(lo / params.experts, params.byCount[counts[lo % params.experts]]);
    auto blockPrice = c.rowPrice() * c.rows;
    unsigned block = (cost - prev.cost) / blockPrice;
    auto within = (cost - prev.cost) % blockPrice;
    unsigned n = c.count();
    lo = 0;
    hi = n;
    while (lo < hi) {
      unsigned mid = lo + (hi - lo) / 2;
      if (c.price(c.point(mid)) < within)
        lo = mid + 1;
      else
        hi = mid;
    }
    return prev.leases + block * n + lo;
  }
  __device__ Lease describe(unsigned id) const {
    unsigned i = lineFor(id), p = i / params.experts, e = i % params.experts;
    unsigned count = counts[e];
    auto v = params.byCount[count];
    if (p) {
      v.states = 1;
      v.strategy = Strategy::stream;
    }
    auto c = cuts(p, v);
    auto prev = i ? lines[i - 1] : LinePrefix{};
    auto rel = id - prev.leases;
    auto block = rel / c.count(), local = rel % c.count();
    auto begin = c.point(local), end = c.point(local + 1);
    auto cost = prev.cost + block * c.rows * c.rowPrice() + c.price(begin);
    return {id,
            owner(cost),
            p,
            e,
            block,
            local,
            begin,
            end,
            c.rows,
            c.pages,
            min(count - block * v.width, unsigned(v.width)),
            lines[e].tokens - count + block * v.width,
            c.price(end) - c.price(begin),
            v};
  }
};
} // namespace jq::l2::ctrl
