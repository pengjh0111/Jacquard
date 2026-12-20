#pragma once
#include "jq/l2/ctrl/dispatch.cuh"

namespace jq::l2::ctrl {
struct Mailboxes {
  unsigned *data, *indices, capacity;
  __device__ l1::Inbox at(unsigned worker, unsigned phase) const {
    worker = 2 * worker + phase;
    auto *first = indices + 2 * worker;
    return {data + worker * capacity, capacity, first, first + 1};
  }
};
struct ControlParams {
  unsigned migrate, alpha, limit, horizon, threshold, spin, initialRate, minTime;
};
struct Forecast {
  Cost total, done, stamp;
  float speed;
  PhaseRange range[2];
  unsigned issued, idle;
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
  unsigned pool[2], end[2], stop;
  struct Candidates {
    unsigned late, early, free;
  };
  Candidates leaders[warpSize], selected;
  __device__ void init(const Bootstrap &b, unsigned capacity) {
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
    }
    __syncthreads();
  }
  __device__ Candidates reduce(Mailboxes mail, ControlParams p) {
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
      bool space = mail.at(i, 0).space() && mail.at(i, 1).space();
      auto poolPhase = unsigned(pool[0] >= end[0]);
      bool room = mail.at(i, poolPhase).space();
      auto &f = workers[i];
      bool eligible = f.remaining() < p.threshold || f.idle;
      list = merge(list, {i, space ? i : Workers, room && eligible ? i : Workers});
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

  template <class Log>
  __device__ bool move(const Bootstrap &b, l1::LeaseTable table, Mailboxes mail, ControlParams p,
                       unsigned hysteresis, Candidates pair, Log &log) {
    unsigned late = pair.late, early = pair.early;
    if (!p.migrate || early == Workers || late == early)
      return false;
    auto &src = workers[late], &dst = workers[early];
    auto delay = src.duration(), lead = dst.duration();
    if (!(delay > lead + hysteresis))
      return false;
    auto budget = (delay - lead) / (1.f / src.speed + 1.f / dst.speed);
    for (int phase = 1; phase >= 0; --phase) {
      auto &range = src.range[phase];
      if (range.first >= range.end)
        continue;
      unsigned minimum = src.issued + p.horizon;
      unsigned prior = phase ? src.range[0].end - src.range[0].first : 0;
      unsigned lower = range.first + (minimum - min(prior, minimum));
      while (range.end > lower) {
        auto id = range.end - 1;
        if (table.read(id, table.grant(late)) != table.grant(late)) {
          --range.end;
          continue;
        }
        auto price = b.price(phase, range.end) - b.price(phase, id);
        if (price > budget || !(max(delay - price / src.speed, lead + price / dst.speed) < delay))
          return false;
        if (!table.migrate(id, table.grant(late), late, early))
          continue;
        range.end = id;
        src.total -= price;
        dst.total += price;
        log.transfer(id, late, early, delay, lead, false);
        if (!mail.at(early, phase).publish(id))
          __trap();
        return true;
      }
    }
    return false;
  }
  template <class Log>
  __device__ unsigned decide(const Bootstrap &b, l1::LeaseTable table, Mailboxes mail,
                             ControlParams p, unsigned hysteresis, Log log) {
    unsigned moves = 0;
    while (true) {
      auto pair = reduce(mail, p);
      if (!threadIdx.x) {
        stop = moves == p.limit || !move(b, table, mail, p, hysteresis, pair, log);
        if (stop && pair.free < Workers) {
          auto phase = unsigned(pool[0] >= end[0]);
          if (pool[phase] < end[phase]) {
            auto id = pool[phase]++, target = pair.free;
            auto &dst = workers[target];
            if (!table.assign(id, target))
              __trap();
            log.transfer(id, Workers, target, 0, dst.duration(), true);
            dst.total += b.create(id).cost;
            if (!mail.at(target, phase).publish(id))
              __trap();
          }
        }
      }
      __syncthreads();
      if (stop)
        break;
      ++moves;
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
    init(b, mail.capacity);
    while (!events.ready(ready, Workers)) {
    }
    for (unsigned i = threadIdx.x; i < Workers; i += blockDim.x)
      workers[i].speed = float(params.initialRate) / (1u << 16);
    while (true) {
      for (unsigned i = threadIdx.x; i < Workers; i += blockDim.x)
        workers[i].update(progress[i].sample(), params);
      if (!threadIdx.x)
        stop = events.ready(done, total);
      __syncthreads();
      if (stop)
        break;
      decide(b, table, mail, params, hysteresis, log);
      __nanosleep(params.spin);
    }
  }
};
} // namespace jq::l2::ctrl
