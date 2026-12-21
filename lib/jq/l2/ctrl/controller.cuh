#pragma once
#include "jq/l2/ctrl/dispatch.cuh"

namespace jq::l2::ctrl {
struct Credit {
  unsigned id, prefix;
};
// A transferred grant belongs to either side of the owner's uncut
// interval. Keep cumulative prices for the two ordered tails in one array.
struct Incoming {
  Credit *entries;
  unsigned &size;
  unsigned capacity;
  __device__ unsigned sum(unsigned n) const { return n ? entries[n - 1].prefix : 0; }
  // A worker can absorb a returned key into an implicit interval and
  // advance its inbox without releasing the corresponding credit.
  __device__ bool space(l1::LeaseTable table, unsigned worker) {
    if (size == capacity) {
      unsigned n = 0, removed = 0;
      for (unsigned i = 0; i < size; ++i) {
        auto item = entries[i];
        if (table.read(item.id, table.unassigned()) != table.grant(worker))
          removed = item.prefix - (n ? entries[n - 1].prefix : 0);
        else
          entries[n++] = {item.id, item.prefix - removed};
      }
      size = n;
    }
    return size < capacity;
  }
  __device__ void insert(unsigned id, unsigned cost) {
    unsigned i = size++;
    while (i && entries[i - 1].id > id) {
      entries[i] = {entries[i - 1].id, entries[i - 1].prefix + cost};
      --i;
    }
    entries[i] = {id, sum(i) + cost};
  }
  __device__ unsigned split(unsigned boundary) const {
    unsigned a = 0, b = size;
    while (a < b) {
      unsigned i = a + (b - a) / 2;
      if (entries[i].id < boundary)
        a = i + 1;
      else
        b = i;
    }
    return a;
  }
};
struct Mailboxes {
  unsigned *data, *indices, capacity;
  Credit *credits;
  unsigned bound;
  unsigned *tickets = nullptr;
  __device__ Incoming incoming(unsigned worker, unsigned phase, unsigned &size) const {
    return {credits + (2 * worker + phase) * bound, size, bound};
  }
  __device__ l1::Inbox at(unsigned worker, unsigned phase) const {
    worker = 2 * worker + phase;
    auto *first = indices + 2 * worker;
    return {data + worker * capacity, capacity, first, first + 1,
            tickets ? tickets + worker * capacity : nullptr};
  }
};
struct ControlParams {
  unsigned migrate, alpha, limit, horizon, threshold, spin, initialRate, minTime;
};
struct Forecast {
  Cost total, done, stamp;
  float speed;
  PhaseRange range[2];
  unsigned issued, idle, granted, received[2];
  __device__ Cost remaining() const { return total - min(total, done); }
  __device__ float duration() const { return float(remaining()) / speed; }
  __device__ void update(const l1::Progress &p, ControlParams params) {
    issued = max(issued, p.issued);
    if (p.time >= stamp)
      idle = p.idle;
    if (p.cost <= done)
      return;
    if (p.time <= stamp || p.time - stamp < params.minTime) {
      done = p.cost;
      return;
    }
    float measured = float(p.cost - done) / float(p.time - stamp);
    auto alpha = float(params.alpha) / (1u << 16);
    speed = done ? speed + alpha * (measured - speed) : measured;
    done = p.cost;
    stamp = p.time;
  }
};
template <unsigned Workers> struct Controller {
  Forecast workers[Workers];
  unsigned pool[2], end[2], stop, batch;
  struct Candidates {
    unsigned late, early, free;
  };
  Candidates leaders[warpSize], selected;
  __device__ void init(const Bootstrap &b) {
    auto i = threadIdx.x;
    if (!i) {
      for (unsigned p = 0; p < 2; ++p) {
        auto first = b.routed(b.params, p);
        pool[p] = first + b.assigned(b.params, p);
        end[p] = first + b.prefix[b.E].leases.v[p];
      }
    }
    for (; i < Workers; i += blockDim.x) {
      workers[i] = {b.forecast(i),
                    0,
                    l0::globaltimer_ns(),
                    0,
                    {b.interval(b.params, 0, i), b.interval(b.params, 1, i)},
                    0,
                    0};
      auto &f = workers[i];
      for (auto r : f.range)
        f.granted += r.end - r.first;
    }
    __syncthreads();
  }
  __device__ Candidates reduce(l1::LeaseTable table, Mailboxes mail, ControlParams p) {
    auto better = [&](unsigned a, unsigned b, bool late) {
      if (a >= Workers)
        return b;
      if (b >= Workers)
        return a;
      auto x = workers[a].duration(), y = workers[b].duration();
      return x == y ? min(a, b) : ((late ? x > y : x < y) ? a : b);
    };
    auto merge = [&](Candidates a, Candidates b) {
      return Candidates{better(a.late, b.late, true), better(a.early, b.early, false),
                        better(a.free, b.free, false)};
    };
    auto lane = threadIdx.x % warpSize, warp = threadIdx.x / warpSize;
    Candidates list{Workers, Workers, Workers};
    for (unsigned i = threadIdx.x; i < Workers; i += blockDim.x) {
      auto &f = workers[i];
      // Pool grants are required for progress. Only eligible destinations
      // need to read the ring and reclaim stale credits for that phase.
      auto phase = unsigned(pool[0] >= end[0]);
      bool eligible = f.remaining() < p.threshold || f.idle;
      bool room = pool[phase] < end[phase] && eligible && mail.at(i, phase).space() &&
                  mail.incoming(i, phase, f.received[phase]).space(table, i);
      // A migration is optional. Rank from the sampled state and inspect
      // the selected ring before committing the suffix in move().
      bool donor = f.granted - min(f.granted, f.issued) > p.horizon;
      list = merge(list, {donor ? i : Workers, i, room ? i : Workers});
    }
    auto fold = [&](Candidates a) {
#pragma unroll
      for (unsigned d = warpSize / 2; d; d /= 2) {
        Candidates other{__shfl_down_sync(fullWarpMask, a.late, d),
                         __shfl_down_sync(fullWarpMask, a.early, d),
                         __shfl_down_sync(fullWarpMask, a.free, d)};
        a = merge(a, other);
      }
      return a;
    };
    list = fold(list);
    if (!lane)
      leaders[warp] = list;
    __syncthreads();
    if (!warp) {
      list = fold(lane < blockDim.x / warpSize ? leaders[lane]
                                               : Candidates{Workers, Workers, Workers});
      if (!lane)
        selected = list;
    }
    __syncthreads();
    return selected;
  }

  // A suffix may span both incoming runs, the uncut interval and
  // both phases. Search a contiguous run at a time, in descending key
  // order. The lease CAS rejects raced issues and holes in the interval.
  template <class Log>
  __device__ unsigned move(const Bootstrap &b, l1::LeaseTable table, Mailboxes mail,
                           ControlParams p, unsigned hysteresis, Candidates pair, unsigned limit,
                           Log &log) {
    unsigned late = pair.late, early = pair.early;
    if (!p.migrate || late == Workers || late == early || !limit)
      return 0;
    auto &src = workers[late], &dst = workers[early];
    auto delay = src.duration(), lead = dst.duration();
    if (!(delay > lead + hysteresis))
      return 0;
    auto budget = (delay - lead) / (1.f / src.speed + 1.f / dst.speed);
    unsigned available = src.granted - min(src.granted, src.issued);
    limit = min(limit, available - min(available, p.horizon));
    unsigned moved = 0;
    for (int phase = 1; phase >= 0 && moved < limit; --phase) {
      auto &range = src.range[phase];
      auto in = mail.incoming(late, phase, src.received[phase]);
      auto out = mail.incoming(early, phase, dst.received[phase]);
      auto box = mail.at(early, phase);
      while (moved < limit && (in.size || range.first < range.end)) {
        bool extra =
            range.first == range.end || (in.size && in.entries[in.size - 1].id >= range.end);
        unsigned endKey = extra ? in.size : range.end;
        unsigned first = extra ? (range.first == range.end ? 0 : in.split(range.end)) : range.first;
        auto price = [&](unsigned index) { return extra ? in.sum(index) : b.price(phase, index); };
        auto last = price(endKey);
        auto lo = max(first, endKey - min(endKey, limit - moved)), hi = endKey;
        while (lo < hi) {
          auto mid = lo + (hi - lo) / 2;
          if (float(last - price(mid)) <= budget)
            hi = mid;
          else
            lo = mid + 1;
        }
        // A stale high key must not hide a cheaper live suffix.
        if (lo == endKey) {
          auto id = extra ? in.entries[endKey - 1].id : endKey - 1;
          if (table.read(id, table.grant(late)) == table.grant(late))
            return moved;
          if (extra)
            --in.size;
          else
            --range.end;
          continue;
        }
        while (endKey > lo) {
          if (!box.space() || !out.space(table, early))
            return moved;
          unsigned idx = --endKey;
          auto id = extra ? in.entries[idx].id : idx;
          auto next = price(idx), cost = last - next;
          last = next;
          auto before = src.duration(), after = dst.duration();
          if (!(max(before - cost / src.speed, after + cost / dst.speed) < before))
            return moved;
          auto when = l0::globaltimer_ns();
          bool won = table.migrate(id, table.grant(late), late, early);
          if (extra)
            --in.size;
          else
            --range.end;
          if (!won)
            continue;
          auto ticket = log.transfer(id, late, early, before, after, false, when);
          out.insert(id, cost);
          src.total -= cost;
          dst.total += cost;
          --src.granted;
          ++dst.granted;
#ifdef JQ_KERNEL_TIMING
          timing::cta(34);
#endif
          if (!box.publish(id, ticket))
            __trap();
#ifdef JQ_KERNEL_TIMING
          timing::cta(35);
#endif
          ++moved;
          budget -= cost;
        }
      }
    }
    return moved;
  }
  template <class Log>
  __device__ unsigned decide(const Bootstrap &b, l1::LeaseTable table, Mailboxes mail,
                             ControlParams p, unsigned hysteresis, Log log) {
    unsigned moves = 0;
    while (true) {
#ifdef JQ_KERNEL_TIMING
      timing::cta(32);
#endif
      auto pair = reduce(table, mail, p);
#ifdef JQ_KERNEL_TIMING
      timing::cta(33);
#endif

      if (!threadIdx.x) {
        batch = move(b, table, mail, p, hysteresis, pair, p.limit - moves, log);
        stop = !batch;
        if (stop && pair.free < Workers) {
          auto phase = unsigned(pool[0] >= end[0]);
          if (pool[phase] < end[phase]) {
            auto id = pool[phase]++, target = pair.free;
            auto &dst = workers[target];
            auto when = l0::globaltimer_ns();
            if (!table.assign(id, target))
              __trap();
            auto ticket = log.transfer(id, Workers, target, 0, dst.duration(), true, when);
            auto cost = b.price(phase, id + 1) - b.price(phase, id);
            mail.incoming(target, phase, dst.received[phase]).insert(id, cost);
            ++dst.granted;
            dst.total += cost;
            if (!mail.at(target, phase).publish(id, ticket))
              __trap();
          }
        }
      }
      __syncthreads();
      if (stop)
        break;
      moves += batch;
    }
    __syncthreads();
    return moves;
  }
  // The external opening has no router region. Outline the disjoint
  // controller CTA there to keep its live values out of the expert CFG.
  template <class... Args> __device__ __noinline__ void separate(const Bootstrap &b, Args... args) {
    run(b, args...);
  }
  template <bool Internal, class... Args>
  __device__ __forceinline__ void execute(const Bootstrap &b, Args... args) {
    if constexpr (Internal)
      run(b, args...);
    else
      separate(b, args...);
  }
  template <class Log>
  __device__ __forceinline__ void run(const Bootstrap &b, l1::LeaseTable table, Mailboxes mail,
                                      l1::Progress *progress, l1::Counters events, unsigned ready,
                                      unsigned done, const ControlParams *pt, unsigned hysteresis,
                                      Log log) {
    auto params = *pt;
    unsigned total = b.total();
    init(b);
    while (!events.ready(ready, Workers)) {
    }
    for (unsigned i = threadIdx.x; i < Workers; i += blockDim.x)
      workers[i].speed = float(params.initialRate) / (1u << 16);
    while (true) {
#ifdef JQ_KERNEL_TIMING
      timing::cta(30);
#endif
      for (unsigned i = threadIdx.x; i < Workers; i += blockDim.x)
        workers[i].update(progress[i].sample(), params);
      if (!threadIdx.x)
        stop = events.ready(done, total);
      __syncthreads();
#ifdef JQ_KERNEL_TIMING
      timing::cta(31);
#endif
      if (stop)
        break;
      decide(b, table, mail, params, hysteresis, log);
#ifdef JQ_KERNEL_TIMING
      timing::cta(36);
#endif
      __nanosleep(params.spin);
#ifdef JQ_KERNEL_TIMING
      timing::cta(37);
#endif
    }
#ifdef JQ_KERNEL_TIMING
    timing::cta(38);
#endif
  }
};
} // namespace jq::l2::ctrl
