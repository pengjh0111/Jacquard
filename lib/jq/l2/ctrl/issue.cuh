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
  __device__ bool operator()(const Lease &l, unsigned offset, unsigned target) const {
    if (!l.projection)
      return true;
    unsigned n = min(l.end - l.begin, l.blocks);
    for (unsigned i = 0; i < n; ++i) {
      unsigned b = (l.begin + i) % l.blocks;
      if (!events.ready(first + offset + b * l.variant.width, target))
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
