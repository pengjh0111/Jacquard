#pragma once
#include "jq/l1/counters.cuh"
#include "jq/l1/lease_table.cuh"
#include "jq/l1/leases.cuh"
#include "jq/l1/progress.cuh"
#include "jq/l2/ctrl/bootstrap.cuh"
#include "jq/l2/ctrl/modes.cuh"
#include "jq/l2/ctrl/worker.cuh"

namespace jq::l2::ctrl {
struct Fragment {
  Lease lease;
  Part part;
  unsigned row, page, pages, last;
  unsigned done;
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
  l1::Inbox inbox{};
};

// The sole control item owns non-atomic cursors. Its queue hand-off
// transfers that ownership. Producers and consumers never take this lock.
template <unsigned Capacity, unsigned Depth> struct Dispatch {
  WorkQueues<Capacity> queues;
  l1::Leases local;
  unsigned ids[Capacity];
  unsigned next, end, issued, completed, nextStatic, staticEnd, stride;
  Cost doneCost;
  unsigned head, tail;
  ModeState mode;
  Lease current;
  unsigned residentKey, residentPhase;
  uint64_t residentFull;
  Fragment frames[Capacity];
  Operands<Depth> operands[Capacity];

  using Ref = Fragment::Ref;
  __device__ unsigned oldest() { return Ref(head).load(cuda::memory_order_acquire); }
  __device__ Fragment &fragment(Item item) { return frames[item.key % Capacity]; }
  __device__ Operands<Depth> &pages(Item item) { return operands[item.key % Capacity]; }
  __device__ void enqueue(Item item) {
    // Each active frame contributes at most one entry per queue. All
    // readers release the queue before executing anything.
    while (!queues.publish(item)) {
    }
  }
  __device__ void init(DispatchContext c) {
    queues.init();
    residentKey = UINT_MAX;
    residentPhase = 1;
    l0::mbar_init(&residentFull, warpSize * c.bootstrap.params.shape.pages[0]);
    l0::fence_mbar_init();
    local = {ids, Capacity, 0, 0, 0, 0};
    nextStatic = c.owner;
    staticEnd = c.bootstrap.staticCount();
    stride = c.bootstrap.params.workers;
    next = staticEnd + c.bootstrap.boundary(c.owner);
    end = staticEnd + c.bootstrap.boundary(c.owner + 1);
    issued = completed = head = tail = 0;
    doneCost = 0;
    c.progress->publish(0, 0, 0, nextStatic >= staticEnd && next == end);
    refill();
    mode.init(c.modes.entries && local.size
                  ? c.modes.choose(c.bootstrap, c.bootstrap.create(ids[0]), ids + 1, local.size - 1,
                                   0, true)
                  : 0);
    Item item{};
    item.kind = WorkKind::control;
    enqueue(item);
  }

  template <class Log> __device__ void retire(DispatchContext c, Log &log) {
    unsigned first = oldest();
    while (first != tail) {
      auto &f = frames[first % Capacity];
      if (!f.complete())
        break;
      if (f.last) {
        if (!c.table.complete(f.lease.id, c.owner))
          __trap();
        doneCost += f.lease.cost;
        ++completed;
        c.progress->publish(doneCost, completed, issued,
                            issued == completed && nextStatic >= staticEnd && next == end &&
                                local.issue == local.size);
        log.complete(f.lease, c.progress);
        c.counters.notify(c.globalDone);
      }
      Ref(head).store(++first, cuda::memory_order_release);
    }
  }

  // Refill from the implicit sorted interval only after the previous
  // materialized chunk has been issued. Never replay an expanded ID.
  __device__ void refill() {
    if (local.issue != local.size)
      return;
    local.size = local.issue = local.expand = 0;
    while (nextStatic < staticEnd && local.size < Capacity) {
      local.ids[local.size++] = nextStatic;
      nextStatic += stride;
    }
    if (local.size)
      return;
    auto n = min(end - next, Capacity);
    for (unsigned i = 0; i < n; ++i)
      local.ids[i] = next++;
    local.size = n;
  }

  template <class Log> __device__ bool start(DispatchContext c, Log &log) {
    refill();
    if (!local.size && c.inbox.capacity) {
      unsigned incoming;
      while (local.size < Capacity && c.inbox.receive(incoming))
        if (!local.insert(incoming))
          __trap();
    }
    if (local.issue == local.size)
      return false;
    auto id = local.ids[local.issue++];
    auto lease = c.bootstrap.create(id);
    auto initial = lease.owner == c.bootstrap.params.workers ? c.table.unassigned()
                                                             : c.table.grant(lease.owner);
    if (!c.table.issue(id, initial, c.owner)) {
      local.expand = local.issue;
      return false;
    }
    current = lease;
    mode.desired = c.modes.choose(c.bootstrap, lease, ids + local.issue, local.size - local.issue,
                                  mode.active, false);
    local.page = lease.begin;
    ++issued;
    log.start(lease);
    c.progress->publish(doneCost, completed, issued, false);
    return true;
  }

  template <class Log> __device__ bool control(DispatchContext c, Item controlItem, Log log) {
    auto before = oldest();
    bool expanded = false;
    retire(c, log);
    if (tail - oldest() < Capacity && (local.expand < local.issue || start(c, log))) {
      if (mode.active != mode.desired) {
        if (oldest() == tail)
          mode.drain();
        enqueue(controlItem);
        return false;
      }
      auto &l = current;
      bool resident = l.variant.strategy == Strategy::resident;
      bool fill = resident && residentKey != l.offset;
      // A new block cannot evict the current one while a frame still reads it.
      if (fill && oldest() != tail) {
        enqueue(controlItem);
        return before != oldest();
      }
      if (fill) {
        residentKey = l.offset;
        residentPhase ^= 1;
      }
      expanded = true;
      auto &f = frames[tail % Capacity];
      auto row = local.page / l.pages;
      auto stop = min((row + 1) * l.pages, l.end);
      auto cuts = c.bootstrap.cuts(l.projection, l.variant);
      f = {l,
           l.id < staticEnd ? Part{0, 1} : cuts.parts(row, l.local),
           row,
           local.page % l.pages,
           stop - local.page,
           unsigned(stop == l.end),
           0};
      local.page = stop;
      if (f.last)
        local.expand = local.issue;
      operands[tail % Capacity].init();
      Item item{};
      item.key = tail++;
      item.lease = l.id;
      item.expert = l.expert;
      item.block = l.block;
      item.row = row;
      item.page = f.page;
      item.pages = f.pages;
      item.variant = l.variant.width / 8 + (l.variant.states - 1) * 64;
      item.event =
          l.offset +
          (l.id < staticEnd ? c.bootstrap.lines[c.bootstrap.params.experts - 1].tokens : 0u);
      item.target =
          l.projection ? (l.id < staticEnd
                              ? c.bootstrap.sharedRows
                              : c.bootstrap.params.shape.rows[0] /
                                    c.bootstrap.params.byCount[c.bootstrap.counts[l.expert]].states)
                       : 0;
      item.kind = WorkKind::wload;
      enqueue(item);
      if (l.variant.strategy == Strategy::permute && !l.block && !row && !f.page) {
        item.kind = WorkKind::permute;
        enqueue(item);
      }
      if (!resident || fill) {
        auto activation = item;
        activation.kind = WorkKind::aload;
        if (fill)
          activation.pages = 1;
        enqueue(activation);
      }
      item.kind = WorkKind::chain;
      enqueue(item);
    }
    bool progress = expanded || before != oldest();
    enqueue(controlItem);
    return progress;
  }

  template <class W, class A, class Dependencies>
  __device__ __forceinline__ Selection select(unsigned mask, unsigned scan, W &weights, A &act,
                                              unsigned reserve, unsigned reserveAct,
                                              Dependencies ready) {
    return queues.select(mask, scan, [&](const Item &item, Ticket &ticket) {
      auto &p = pages(item);
      switch (item.kind) {
      case WorkKind::wload:
        return p.weights.bind(weights, item.page, reserve, item.key == oldest(), ticket);
      case WorkKind::aload:
        if (fragment(item).lease.variant.strategy == Strategy::resident)
          return true;
        return ready(item) &&
               p.activations.bind(act, item.page, reserveAct, item.key == oldest(), ticket);
      case WorkKind::chain:
        if (fragment(item).lease.variant.strategy == Strategy::resident)
          return p.weights.ready(weights, item.page) &&
                 l0::mbar_test_wait_parity(&residentFull, residentPhase);
        return ready(item) && p.ready(weights, act, item.page);
      default:
        return true;
      }
    });
  }
};
} // namespace jq::l2::ctrl
