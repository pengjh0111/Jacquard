#pragma once

#include "jq/l0/mbarrier.cuh"
#include <cuda/atomic>

namespace jq::l1 {
struct Ticket {
  int slot;
  unsigned phase;
  __device__ explicit operator bool() const { return slot >= 0; }
};

// Shared by the page pool and equal-sized slices of the activation area.
// A failed CAS returns immediately to selection. The reservation is a count,
// so the oldest lease can take any slot, including one just returned.
template <int Capacity> struct Pool {
  static_assert(Capacity > 0 && Capacity <= 64);
  using Mask = unsigned long long;
  using Free = cuda::atomic_ref<Mask, cuda::thread_scope_block>;
  Mask available;
  uint64_t full[Capacity], empty[Capacity];
  unsigned phase[Capacity];

  __device__ void init(int slots, int arrivals = 1) {
    available = ~Mask(0) >> (64 - slots);
    for (int i = 0; i < slots; ++i) {
      phase[i] = 0;
      l0::mbar_init(full + i, arrivals);
      l0::mbar_init(empty + i, 1);
    }
    l0::fence_mbar_init();
  }

  __device__ Ticket acquire(int reserve, bool oldest) {
    Free free(available);
    auto bits = free.load(cuda::memory_order_relaxed);
    if (__popcll(bits) <= (oldest ? 0 : reserve))
      return {-1, 0};
    int i = __ffsll(bits) - 1;
    if (!free.compare_exchange_strong(bits, bits & (bits - 1), cuda::memory_order_acquire,
                                      cuda::memory_order_relaxed))
      return {-1, 0};
    auto p = phase[i];
    if (!l0::mbar_test_wait_parity(empty + i, p ^ 1)) {
      free.fetch_or(Mask(1) << i, cuda::memory_order_release);
      return {-1, 0};
    }
    return {i, p};
  }

  __device__ uint64_t *expect(Ticket t, unsigned bytes) {
    l0::mbar_arrive_expect_tx(full + t.slot, bytes);
    return full + t.slot;
  }
  __device__ bool ready(Ticket t) { return l0::mbar_test_wait_parity(full + t.slot, t.phase); }
  __device__ void wait(Ticket t) { l0::mbar_wait_parity(full + t.slot, t.phase); }
  __device__ void release(Ticket t) {
    phase[t.slot] = t.phase ^ 1;
    l0::mbar_arrive(empty + t.slot);
    Free(available).fetch_or(Mask(1) << t.slot, cuda::memory_order_release);
  }
};
} // namespace jq::l1
