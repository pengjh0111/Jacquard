#pragma once
#include "jq/l1/counters.cuh"
#include "jq/l1/lease_table.cuh"
#include "jq/l1/local_set.cuh"
#include "jq/l1/page_pool.cuh"
#include "jq/l2/ctrl/bootstrap.cuh"

namespace jq::l2::ctrl {
struct HiddenReady {
  l1::Counters events;
  unsigned first;
  // One device-scope RMW per *merged* producer. Each RMW acquires
  // earlier writers in the word and releases the CTA's activation stores.
  __device__ void publish(unsigned block, unsigned band, unsigned rows, unsigned words,
                          bool sliced) const {
    auto index = first + block * max(1u, words);
    if (sliced)
      cuda::atomic_ref<unsigned, cuda::thread_scope_device>(events.base[index + band / 32])
          .fetch_or(1u << (band % 32), cuda::memory_order_acq_rel);
    else
      events.arrive_last(index, 1, rows);
  }
  __device__ static unsigned mask(unsigned word, unsigned lo, unsigned hi) {
    unsigned left = lo - min(lo, 32 * word);
    unsigned right = min(32u, hi - 32 * word);
    return (~0u << left) & (~0u >> (32 - right));
  }
  __device__ bool covers(const Lease &l, unsigned block, unsigned rows, unsigned words) const {
    // Intersect the half-open page cut with producer bands in a common
    // integer coordinate system. Boundaries can bisect a producer band.
    unsigned lo = l.page * rows / l.pages;
    unsigned hi = Bootstrap::ceilDiv(l.stop * rows, l.pages);
    for (unsigned word = lo / 32; word < Bootstrap::ceilDiv(hi, 32); ++word) {
      unsigned wanted = mask(word, lo, hi);
      unsigned available = l0::ld_acquire_gpu(events.base + first + block * words + word);
      if ((available & wanted) != wanted)
        return false;
    }
    return true;
  }
  __device__ bool operator()(const Lease &l, unsigned offset, unsigned target, unsigned words = 0,
                             bool sliced = false) const {
    if (!l.projection)
      return true;
    unsigned n = min(l.end - l.begin, l.blocks);
    for (unsigned i = 0; i < n; ++i) {
      unsigned b = (l.begin + i) % l.blocks;
      unsigned block = offset + b * l.variant.width;
      if (sliced ? !covers(l, block, target, words)
                 : !events.ready(first + block * max(1u, words), target))
        return false;
    }
    return true;
  }
};

template <unsigned Depth, unsigned Units, unsigned Capacity>
__device__ l1::PageWindow issue(l1::PagePool<Units> &pool, l1::LocalSet<Capacity> &pending,
                                l1::PendingLease key, l1::LeaseTable table, unsigned initial,
                                unsigned worker, unsigned workers, unsigned stride,
                                unsigned reserve, bool oldest) {
  auto window = pool.template acquire<Depth>(stride, reserve, oldest);
  if (!window) {
#ifdef JQ_KERNEL_TIMING
    timing::mark(40, key.id);
#endif
    return {};
  }
  auto grant = initial == workers ? table.unassigned() : table.grant(initial);
  pending.remove(key);
#ifdef JQ_KERNEL_TIMING
  timing::mark(41, key.id);
#endif
  if (!table.issue(key.id, grant, worker)) {
#ifdef JQ_KERNEL_TIMING
    timing::mark(42, key.id);
#endif
    pool.template release<Depth>(window, 0);
    return {};
  }
#ifdef JQ_KERNEL_TIMING
  timing::mark(43, key.id);
#endif
  return window;
}
} // namespace jq::l2::ctrl
