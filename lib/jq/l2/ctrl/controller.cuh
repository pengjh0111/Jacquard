#pragma once
#include "jq/l2/ctrl/dispatch.cuh"

namespace jq::l2::ctrl {
struct Mailboxes {
  unsigned *data, *indices, capacity;
  __device__ l1::Inbox at(unsigned worker) const {
    auto *first = indices + 2 * worker;
    return {data + worker * capacity, capacity, first, first + 1};
  }
};
struct ControlParams {
  unsigned migrate, alpha, limit, horizon, threshold, spin, initialRate, minTime;
};
struct Forecast {
  Cost total, done, stamp;
  double speed;
  unsigned first, end, last, received, issued, statics;
  __device__ Cost remaining() const { return total - min(total, done); }
  __device__ double duration() const { return double(remaining()) / speed; }
  __device__ void update(const l1::Progress &p, ControlParams params) {
    issued = max(issued, p.issued);
    if (p.cost <= done)
      return;
    if (p.time <= stamp || p.time - stamp < params.minTime) {
      done = p.cost;
      return;
    }
    double measured = double(p.cost - done) / double(p.time - stamp);
    auto alpha = double(params.alpha) / (1u << 16);
    speed = done ? speed + alpha * (measured - speed) : measured;
    done = p.cost;
    stamp = p.time;
  }
};
template <unsigned Workers> struct Controller {
  Forecast workers[Workers];
  unsigned pool, stop, space;
  __device__ void init(Bootstrap b, unsigned capacity) {
    auto i = threadIdx.x;
    auto base = b.staticCount();
    if (!i) {
      pool = base + b.assigned();
      space = Workers * capacity;
    }
    if (i < Workers) {
      auto first = b.boundary(i), end = b.boundary(i + 1);
      auto statics = (base + Workers - 1 - i) / Workers;
      workers[i] = {b.start(end) - b.start(first) + b.staticLoad(i),
                    0,
                    l0::globaltimer_ns(),
                    0,
                    base + first,
                    base + end,
                    base + end,
                    0,
                    0,
                    statics};
    }
    __syncthreads();
  }
  template <class Log>
  __device__ unsigned decide(Bootstrap b, l1::LeaseTable table, Mailboxes mail, ControlParams p,
                             unsigned hysteresis, unsigned total, Log log) {
    unsigned moves = 0;
    while (moves < p.limit) {
      unsigned late = 0;
      for (unsigned i = 1; i < Workers; ++i)
        if (workers[i].duration() > workers[late].duration())
          late = i;
      auto &src = workers[late];
      unsigned early = Workers;
      for (unsigned i = 0; i < Workers; ++i) {
        auto &dst = workers[i];
        if (dst.received == mail.capacity || dst.last >= src.end || i == late)
          continue;
        if (early == Workers || dst.duration() < workers[early].duration())
          early = i;
      }
      bool moved = false;
      if (p.migrate && early < Workers && space > total - pool) {
        auto &dst = workers[early];
        auto delay = src.duration(), lead = dst.duration();
        if (delay > lead + hysteresis) {
          auto lower = src.first + src.issued - min(src.issued, src.statics);
          for (auto id = src.end; id > max(lower, dst.last);) {
            --id;
            if (id - lower < p.horizon)
              break;
            if (table.read(id, table.grant(late)) != table.grant(late))
              continue;
            auto price = b.create(id).cost;
            if (!(max(delay - price / src.speed, lead + price / dst.speed) < delay))
              continue;
            if (!table.migrate(id, table.grant(late), late, early))
              continue;
            src.end = id;
            src.total -= price;
            dst.total += price;
            dst.last = id + 1;
            ++dst.received;
            --space;
            log.transfer(id, late, early, delay, lead, false);
            if (!mail.at(early).publish(id))
              __trap();
            ++moves;
            moved = true;
            break;
          }
        }
      }
      if (!moved)
        break;
    }
    if (pool < total) {
      unsigned target = Workers;
      for (unsigned i = 0; i < Workers; ++i) {
        auto &dst = workers[i];
        if (dst.received >= mail.capacity || dst.remaining() >= p.threshold)
          continue;
        if (target == Workers || dst.duration() < workers[target].duration())
          target = i;
      }
      if (target < Workers) {
        auto &dst = workers[target];
        auto id = pool++;
        if (!table.assign(id, target))
          __trap();
        log.transfer(id, Workers, target, 0, dst.duration(), true);
        dst.last = id + 1;
        dst.total += b.create(id).cost;
        ++dst.received;
        --space;
        if (!mail.at(target).publish(id))
          __trap();
      }
    }
    return moves;
  }
  template <class Log>
  __device__ void run(Bootstrap b, l1::LeaseTable table, Mailboxes mail, l1::Progress *progress,
                      l1::Counters events, unsigned ready, unsigned done, const ControlParams *pt,
                      unsigned hysteresis, Log log) {
    auto params = *pt;
    unsigned total = b.staticCount() + b.lines[2 * b.params.experts - 1].leases;
    init(b, mail.capacity);
    while (!events.ready(ready, Workers)) {
    }
    unsigned i = threadIdx.x;
    if (i < Workers)
      workers[i].speed = double(params.initialRate) / (1u << 16);
    while (true) {
      if (i < Workers)
        workers[i].update(progress[i].sample(), params);
      __syncthreads();
      if (!i) {
        stop = events.ready(done, total);
        if (!stop)
          decide(b, table, mail, params, hysteresis, total, log);
      }
      __syncthreads();
      if (stop)
        break;
      __nanosleep(params.spin);
    }
  }
};
} // namespace jq::l2::ctrl
