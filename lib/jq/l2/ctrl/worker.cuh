#pragma once
#include "jq/common/trace.cuh"
#include "jq/common/types.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l0/sync.cuh"
#include "jq/l0/wgmma.cuh"
#include "jq/l1/pool.cuh"
#include "jq/l1/ready.cuh"

namespace jq::l2::ctrl {
using l1::Item;
using l1::Ticket;
using l1::WorkKind;
constexpr unsigned capability(WorkKind kind) { return 1u << unsigned(kind); }

struct Selection {
  Item item;
  Ticket ticket;
  bool found, stop;
};

// One elected thread chooses for an executor. The broadcast is also a
// rendezvous before reusing the mailbox for the next decision.
template <int Threads, class Choose>
__device__ __forceinline__ Selection broadcast(Selection &mail, unsigned barrier, Choose choose) {
  auto meet = [&]() {
    if constexpr (Threads == warpSize)
      __syncwarp();
    else
      l0::named_bar_sync(barrier, Threads);
  };
  if (threadIdx.x % Threads == 0)
    mail = choose();
  meet();
  auto result = mail;
  meet();
  return result;
}

template <int Capacity> struct WorkQueues {
  l1::Ready<Capacity> queues[unsigned(WorkKind::control) + 1];
  __device__ void init() {
    for (auto &q : queues)
      q.init();
  }
  __device__ bool publish(Item item) { return queues[unsigned(item.kind)].push(item); }

  // eligible must not block. For operand requests it binds the slot
  // before allowing another issuer to advance the same cursor.
  template <class Eligible>
  __device__ __forceinline__ Selection select(unsigned mask, unsigned scan, Eligible eligible) {
    Selection result{};
    auto tryKind = [&]<WorkKind Kind>() {
      if (!(mask & capability(Kind)))
        return false;
      constexpr bool cursor = Kind == WorkKind::wload || Kind == WorkKind::aload;
      auto ready = [&](const Item &item) { return eligible(item, result.ticket); };
      return queues[unsigned(Kind)].template take<cursor>(scan, ready, result.item);
    };
    result.found = tryKind.template operator()<WorkKind::route>() ||
                   tryKind.template operator()<WorkKind::select>() ||
                   tryKind.template operator()<WorkKind::chain>() ||
                   tryKind.template operator()<WorkKind::wload>() ||
                   tryKind.template operator()<WorkKind::aload>() ||
                   tryKind.template operator()<WorkKind::permute>() ||
                   tryKind.template operator()<WorkKind::combine>() ||
                   tryKind.template operator()<WorkKind::control>();
    return result;
  }
};

// A cell stays occupied from selection through WGMMA retirement. The
// cursor can't wrap onto an unpublished page. The full barrier protects
// the asynchronous write even if the consumer sees the ticket first.
template <int Depth> struct Window {
  using Ref = cuda::atomic_ref<unsigned, cuda::thread_scope_block>;
  unsigned cells[Depth];
  __device__ void init() {
    for (auto &cell : cells)
      cell = 0;
  }
  __device__ Ticket read(unsigned page) {
    auto value = Ref(cells[page % Depth]).load(cuda::memory_order_acquire);
    return {int(value >> 1) - 1, value & 1};
  }
  template <class Pool>
  __device__ bool bind(Pool &pool, unsigned page, unsigned reserve, bool oldest, Ticket &ticket) {
    auto cell = Ref(cells[page % Depth]);
    if (cell.load(cuda::memory_order_acquire))
      return false;
    ticket = pool.acquire(reserve, oldest);
    if (!ticket)
      return false;
    cell.store((unsigned(ticket.slot + 1) << 1) | ticket.phase, cuda::memory_order_release);
    return true;
  }
  template <class Pool> __device__ bool ready(Pool &pool, unsigned page) {
    auto t = read(page);
    return t && pool.ready(t);
  }
  template <class Pool> __device__ int wait(Pool &pool, unsigned page) {
    Ticket t;
    do {
      t = read(page);
    } while (!t);
    pool.wait(t);
    return t.slot;
  }
  template <class Pool> __device__ void retire(Pool &pool, unsigned page) {
    pool.release(read(page));
    Ref(cells[page % Depth]).store(0, cuda::memory_order_release);
  }
};

template <int Depth> struct Operands {
  Window<Depth> weights, activations;
  __device__ void init() {
    weights.init();
    activations.init();
  }
  template <class W, class A> __device__ bool ready(W &w, A &a, unsigned page) {
    return weights.ready(w, page) && activations.ready(a, page);
  }

  template <int Inflight, int Panels, class Math, class W, class A, class Help>
  __device__ __forceinline__ void execute(Math &math, Item item, W &w, A &a, uint8_t *weight,
                                          unsigned wBytes, uint8_t *act, unsigned aBytes, Help help,
                                          bool resident
#ifdef JQ_KERNEL_TRACE
                                          ,
                                          TraceWriter &trace
#endif
  ) {
    static_assert(Inflight > 0 && Inflight < Depth);
    bool leader = threadIdx.x % threadsPerGroup == 0;
    auto release = [&](unsigned page) {
      if (leader) {
        weights.retire(w, page);
        if (!resident)
          activations.retire(a, page);
      }
    };
    math.zero();
    // Keep the accumulator initialization outside the variable-trip pipeline.
    // Without this fence ptxas serializes individual MMAs (M5-D09).
    math.fence();
    l0::wgmma_fence();
    unsigned end = item.page + item.pages;
#pragma unroll 1
    for (unsigned i = item.page; i < end; ++i) {
#ifdef JQ_KERNEL_TRACE
      auto start = clock64();
#endif
      auto ws = weights.wait(w, i);
#ifdef JQ_KERNEL_TRACE
      auto middle = clock64();
      trace.weight += middle - start;
#endif
      auto as = resident ? int(i) : activations.wait(a, i);
#ifdef JQ_KERNEL_TRACE
      trace.activation += clock64() - middle;
#endif
      l0::fence_proxy_async_shared();
      math.template step<Panels>(weight + ws * wBytes, act + as * aBytes);
      l0::wgmma_wait<Inflight>();
      math.fence();
      if (i >= item.page + Inflight)
        release(i - Inflight);
      if (leader && i + 1 < end)
        help();
    }
    l0::wgmma_wait<0>();
    math.fence();
#pragma unroll
    for (unsigned j = 1; j <= Inflight; ++j)
      if (j <= item.pages)
        release(end - j);
  }
};
} // namespace jq::l2::ctrl
