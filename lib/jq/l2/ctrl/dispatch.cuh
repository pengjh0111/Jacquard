#pragma once
#include "jq/l1/counters.cuh"
#include "jq/l1/lease_table.cuh"
#include "jq/l1/leases.cuh"
#include "jq/l1/progress.cuh"
#include "jq/l2/ctrl/bootstrap.cuh"
#include "jq/l2/ctrl/issue.cuh"
#include "jq/l2/ctrl/modes.cuh"
#include "jq/l2/ctrl/worker.cuh"

namespace jq::l2::ctrl {
struct Fragment {
  Lease lease;
  Part part;
  unsigned row, page, pages, last, unit;
  unsigned done, preissued, started;
#ifdef JQ_KERNEL_TRACE
  uint64_t published;
#endif
  using Ref = cuda::atomic_ref<unsigned, cuda::thread_scope_block>;

  __device__ void finish() { Ref(done).store(1, cuda::memory_order_release); }
  __device__ bool complete() { return Ref(done).load(cuda::memory_order_acquire); }
};

struct DispatchContext {
  Bootstrap bootstrap;
  l1::LeaseTable table;
  l1::Progress *progress;
  l1::Counters counters;
  unsigned globalDone, owner;
  ModeTable modes{};
  l1::Inbox inbox[2]{};
  unsigned hBase = 0, packBase = 0, scan = 1, poll = 1, future = 0;
  unsigned preissue = 0, successors = 1;
  const unsigned *feed = nullptr;
  struct Down {
    const char *routed, *shared;
    unsigned bytes, hidden, inner, sharedInner;
    __device__ void prefetch(const Lease &l, unsigned experts, unsigned n) const {
      bool local = l.expert == experts;
      auto base = local ? shared : routed;
      auto height = max(64u, l.variant.tokenRows);
      auto row = (local ? 0 : l.expert * hidden) + height * (l.begin / l.blocks);
      auto stride = 2 * (local ? sharedInner : inner);
      unsigned size = min(n, l.stop - l.page) * bytes;
      for (unsigned i = 0; i < height; ++i)
        l0::prefetch_l2(base + uint64_t(row + i) * stride + l.page * bytes, size);
    }
  } down{};
};

// The sole control item owns non-atomic cursors. Its queue hand-off
// transfers that ownership. Producers and consumers never take this lock.
template <unsigned Capacity, unsigned Depth, unsigned Units, unsigned UnitBytes, unsigned UpK,
          unsigned DownK, bool Direct = false, unsigned BandWords = 0>
struct Dispatch {
  static constexpr unsigned reserveUnits = Units / Capacity;
  static_assert(Units % (Depth * Capacity) == 0);
  __device__ static unsigned stride(const Lease &l) {
    auto rows = l.variant.tokenRows ? l.variant.tokenRows : 64u * l.variant.states;
    auto tokens = l.variant.strategy == Strategy::resident ? 0u : unsigned(l.variant.width);
    auto bytes = (rows + tokens) * (l.projection ? DownK : UpK) * sizeof(cutlass::bfloat16_t);
    return (bytes + UnitBytes - 1) / UnitBytes;
  }
  // Slots and numerical completion have separate lifetimes. Reserve a
  // ticket before publishing each unit. One more than the frame count
  // allows the oldest pending sum to overlap its successor's first page.
  static constexpr unsigned tickets = Capacity + 1;
  struct Completion {
    unsigned done, id, cost, last;
  };
  Completion records[tickets];
  unsigned retired;
  WorkQueues<tickets> queues;
  __device__ void finishSum(unsigned index) {
    Fragment::Ref(records[index % tickets].done).store(1, cuda::memory_order_release);
  }
  __device__ void finish(unsigned index) {
    finishSum(index);
    frames[index % Capacity].finish();
  }
  l1::LocalSet<Capacity + 1> local;
  unsigned issued, completed, cursor, stop;
  uint64_t nextPoll;
  l1::PageWindow reserved;
  Cost doneCost;
  unsigned head, tail, openingLock;
  ModeState mode;
  Lease current;
  unsigned residentKey, residentPhase, residentClaim;
  uint64_t residentFull;
  Fragment frames[Capacity];
  l1::PageWindow windows[Capacity];
  l1::PagePool<Units> pool;

  using Ref = Fragment::Ref;
  __device__ unsigned oldest() { return Ref(head).load(cuda::memory_order_acquire); }
  __device__ Fragment &fragment(Item item) { return frames[item.key % Capacity]; }
  __device__ void enqueue(Item item) {
    // Each ticket contributes at most one entry per queue. All
    // readers release the queue before executing anything.
    while (!queues.publish(item)) {
    }
  }
  __device__ void reset(const DispatchContext &c) {
    queues.init();
    residentKey = UINT_MAX;
    residentPhase = 1;
    l0::mbar_init(&residentFull, warpSize * c.bootstrap.params.shape.pages[0]);
    l0::fence_mbar_init();
    auto &b = c.bootstrap;
    auto &cfg = b.params;
    local.count = 0;
    for (auto &r : local.ranges)
      r = {};
    local.ranges[0] = {c.owner, b.sharedCount(cfg, 0), cfg.workers};
    openingLock = 0;
    issued = completed = retired = head = tail = cursor = stop = 0;
    nextPoll = doneCost = 0;
    current.end = 0;
#ifdef JQ_DIAG_RETAIN_HEAD
    if constexpr (Direct)
      current.id = UINT_MAX;
#endif
    reserved = {};
    mode.init(c.modes.entries && c.modes.entries[0] ? c.modes.entries[0] - 1 : 0);
  }
  __device__ void attach(const DispatchContext &c, unsigned p) {
    auto &b = c.bootstrap;
    auto &cfg = b.params;
    if (p)
      local.ranges[2 * p] = {b.base(cfg, p) + c.owner, b.routed(cfg, p), cfg.workers};
#ifdef JQ_DIAG_CYCLIC
    jq::probe::Cyclic::open(local.ranges[2 * p + 1], c.owner, b.routed(cfg, p),
                            b.prefix[b.E].leases.v[p], cfg);
#else
    auto a = b.interval(cfg, p, c.owner);
    local.ranges[2 * p + 1] = {a.first, a.end, 1};
#endif
  }
  __device__ void activate(const DispatchContext &c) {
    c.progress->publish(0, 0, issued, !issued);
    Item item{};
    item.kind = WorkKind::control;
    enqueue(item);
  }

  template <class Log> __device__ void retire(const DispatchContext &c, Log &log) {
    unsigned first = oldest();
    while (first != tail) {
      auto &f = frames[first % Capacity];
      if (!f.complete() || Fragment::Ref(f.started).load(cuda::memory_order_acquire) == 1)
        break;
      pool.template release<Depth>(windows[first % Capacity], f.pages);
#ifdef JQ_KERNEL_TIMING
      timing::mark(87, first);
#endif
      Ref(head).store(++first, cuda::memory_order_release);
    }
    // Control is the only writer of both cursors. An early sum cannot
    // retire until the feeder and chain have also released their frame.
    while (retired != first) {
      auto &r = records[retired % tickets];
      if (!Ref(r.done).load(cuda::memory_order_acquire))
        break;
      if (r.last) {
#ifdef JQ_KERNEL_TIMING
        timing::mark(44, r.id);
#endif
        if (!c.table.complete(r.id, c.owner))
          __trap();
#ifdef JQ_KERNEL_TIMING
        timing::mark(45, r.id);
#endif
        doneCost += r.cost;
        ++completed;
        c.progress->publish(doneCost, completed, issued, issued == completed);
#ifdef JQ_KERNEL_TIMING
        timing::mark(46, r.id);
#endif
        log.complete(r.id, c.progress);
        c.counters.notify(c.globalDone);
#ifdef JQ_KERNEL_TIMING
        timing::mark(47, r.id);
#endif
      }
      ++retired;
    }
  }

  // A resident frame already owns its whole contiguous run. If the
  // low run rotated out, the only issuer holds the oldest unmet request.
  __device__ bool firstRequest() {
#ifdef JQ_DIAG_PROTECT_RESERVE
    return head == tail;
#else
    return head == tail ||
           (Capacity == 2 && head + 1 == tail && windows[head % Capacity].base >= reserveUnits);
#endif
  }
  __device__ bool stopped() { return Ref(stop).load(cuda::memory_order_acquire); }

  template <class Log> __device__ bool start(const DispatchContext &c, Log &log) {
    if constexpr (requires { log.selecting(); })
      log.selecting();
#ifdef JQ_KERNEL_TIMING
    timing::mark(48, tail);
#endif
    unsigned incoming, ticket = 0;
    // Keep one incoming position for a prerequisite even if all
    // other positions contain blocked down projections.
    if constexpr (!Direct)
      for (unsigned phase = 0; phase < 2; ++phase)
        while (c.inbox[phase].capacity && local.count < Capacity + 1 - phase &&
               c.inbox[phase].receive(incoming, &ticket)) {
          if (!local.insert(incoming))
            __trap();
          if constexpr (requires { log.receive(ticket); })
            log.receive(ticket);
        }
#ifdef JQ_KERNEL_TIMING
    timing::mark(49, tail);
#endif
    auto &b = c.bootstrap;
    if (local.empty()) {
      if (retired == tail) {
        auto now = l0::globaltimer_ns();
        if (now >= nextPoll) {
          nextPoll = now + c.poll;
          if (c.counters.ready(c.globalDone, b.total()))
            Ref(stop).store(1, cuda::memory_order_release);
        }
      }
      return false;
    }
    auto dependency = [&](unsigned id) {
#ifdef JQ_DIAG_RETAIN_HEAD
      // Only the opening lock or the unique control item can write current.
      // Direct removes a head before locate can advance the unit. A retry
      // can therefore retain geometry, but never a ready result or grant.
      if (Direct && id == current.id) {
#ifdef JQ_KERNEL_TIMING
        timing::mark(119, id);
#endif
        if constexpr (requires { log.reused(id); })
          log.reused(id);
      } else
#endif
        current = b.create<Direct>(id, c.owner);
      if (current.projection)
        return HiddenReady{c.counters, c.hBase}(current, b.hOffset(current.expert),
                                                b.hTarget(current.expert), BandWords,
                                                BandWords && current.expert != b.E);
      return current.variant.strategy != Strategy::packed ||
             c.counters.ready(c.packBase + current.expert, b.counts[current.expert]);
    };
    auto ready = [&](unsigned id) {
#ifdef JQ_KERNEL_TIMING
      timing::mark(54, id);
      bool available = dependency(id);
      timing::mark(available ? 55 : 56, id);
      if (available)
#else
      if (dependency(id))
#endif
        return true;
      if constexpr (requires { log.blocked(id); })
        log.blocked(id);
      return false;
    };
    auto prepare = [&](unsigned) {
      if (c.future && current.projection)
        c.down.prefetch(current, b.E, c.future);
    };
#ifdef JQ_KERNEL_TIMING
    timing::mark(50, tail);
#endif
    auto next = [&]() -> l1::PendingLease {
      if constexpr (!Direct)
        return local.select(c.scan, ready, prepare);
      // The unique control item (or the opening lock) owns these cursors.
      // Shared and routed producers precede both consumer intervals.
      for (unsigned i = 0; i < 4; ++i) {
        auto &range = local.ranges[i];
        if (range.first >= range.end)
          continue;
        auto id = range.first;
#ifdef JQ_DIAG_CYCLIC
        if (i & 1)
          id = jq::probe::Cyclic::lease(range, b.W);
#endif
        if (ready(id))
          return {id, i, 0};
        if (!range.prepared) {
          prepare(id);
          range.prepared = 1;
        }
        break;
      }
      return {UINT_MAX, 0, 0};
    };
    auto k = next();
#ifdef JQ_KERNEL_TIMING
    timing::mark(51, tail);
#endif
    if (k.id == UINT_MAX) {
      cursor = current.end;
      return false;
    }
    if constexpr (Direct) {
      reserved = pool.template acquire<Depth>(stride(current), reserveUnits, firstRequest());
      if (reserved) {
        auto &range = local.ranges[k.source];
#ifdef JQ_DIAG_CYCLIC
        if (k.source & 1)
          jq::probe::Cyclic::advance(range, b.W, b.params.sigma);
        else
#endif
          range.first += range.stride;
        range.prepared = 0;
        c.table.issueOwned(k.id, c.owner);
      }
    } else
      reserved = issue<Depth>(pool, local, k, c.table, current.owner, c.owner, b.W, stride(current),
                              reserveUnits, firstRequest());
    if (!reserved) {
      cursor = current.end;
      return false;
    }
    auto desired = c.modes.choose(current, mode.active, !issued);
    mode.desired = desired;
    cursor = current.begin;
    ++issued;
    log.start(current);
    c.progress->publish(doneCost, completed, issued, false);
#ifdef JQ_KERNEL_TIMING
    timing::mark(59, current.id);
#endif

    return true;
  }
  template <class Log>
  __device__ bool expand(const DispatchContext &c, Log &log, bool opening = false) {
#ifdef JQ_DIAG_TIGHT_TICKETS
    constexpr unsigned limit = Capacity;
#else
    constexpr unsigned limit = tickets;
#endif
    if (tail - head == Capacity || tail - retired == limit ||
        (cursor == current.end && !start(c, log)))
      return false;
    if (opening && !tail)
      mode.active = mode.desired;
    if (mode.active != mode.desired) {
      if (retired == tail)
        mode.drain();
      return false;
    }
    auto &l = current;
#ifdef JQ_KERNEL_TIMING
    timing::mark(52, tail);
#endif
    // create() returns the first unit with its coordinates resolved.
    if (cursor != l.begin)
      c.bootstrap.locate(l, cursor);
    if (l.variant.strategy == Strategy::resident && residentKey != l.offset) {
      if (head != tail)
        return false;
      residentKey = l.offset;
      residentPhase ^= 1;
      residentClaim = 0;
    }
    auto w = reserved;
    if (!w)
      w = pool.template acquire<Depth>(stride(current), reserveUnits, firstRequest());
    if (!w)
      return false;
    reserved = {};
    auto &f = frames[tail % Capacity];
    f = {l,      l.part, cursor / l.blocks, l.page, l.stop - l.page, unsigned(cursor + 1 == l.end),
         cursor, 0};
    records[tail % tickets] = {0, l.id, l.cost, f.last};
    ++cursor;
    windows[tail++ % Capacity] = w;
#ifdef JQ_KERNEL_TIMING
    timing::mark(53, tail);
    timing::mark(88, w.base);
    timing::mark(89, w.stride);
    timing::mark(90, w.phases);
#ifdef JQ_DIAG_RELEASE
    timing::mark(134, tail - retired);
#endif
#endif

    return true;
  }
  __device__ Item describe(unsigned index) {
    auto &f = frames[index % Capacity];
    auto &l = f.lease;
    Item item{};
    item.key = index;
    item.lease = l.id;
    item.expert = l.expert;
    item.block = l.block;
    item.row = f.row;
    item.page = f.page;
    item.pages = f.pages;
    item.variant = l.variant.code();
    item.event = l.block * l.variant.width;
    item.kind = WorkKind::chain;
    return item;
  }
  __device__ void publish(const DispatchContext &c, unsigned index) {
    auto item = describe(index);
    item.event += c.bootstrap.hOffset(item.expert);
    if (c.feed && c.feed[item.variant]) {
      item.kind = WorkKind::feed;
#ifdef JQ_KERNEL_TRACE
      fragment(item).published = l0::globaltimer_ns();
#endif
#ifdef JQ_KERNEL_TIMING
      timing::mark(57, index);
#endif
      enqueue(item);
      item.kind = WorkKind::chain;
    }
#ifdef JQ_KERNEL_TIMING
    timing::mark(58, index);
#endif
    enqueue(item);
  }
};
} // namespace jq::l2::ctrl
