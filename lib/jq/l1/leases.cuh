#pragma once
#include <cstdint>
#include <cuda/atomic>

namespace jq::l1 {
// One controller publishes to each destination. Monotonic positions let
// the reader distinguish empty from full across the physical wrap.
struct Inbox {
  using Index = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;
  uint32_t *data, capacity, *head, *tail, *tickets = nullptr;
  __device__ bool space() const {
    auto n = Index(*tail).load(cuda::memory_order_relaxed);
    return n - Index(*head).load(cuda::memory_order_acquire) < capacity;
  }
  __device__ bool publish(uint32_t lease, unsigned ticket = 0) const {
    if (!space())
      return false;
    auto n = Index(*tail).load(cuda::memory_order_relaxed);
    data[n % capacity] = lease;
    if (tickets)
      tickets[n % capacity] = ticket;
    Index(*tail).store(n + 1, cuda::memory_order_release);
    return true;
  }
  __device__ bool receive(uint32_t &lease, unsigned *ticket = nullptr) const {
    auto n = Index(*head).load(cuda::memory_order_relaxed);
    if (n == Index(*tail).load(cuda::memory_order_acquire))
      return false;
    lease = data[n % capacity];
    if (ticket && tickets)
      *ticket = tickets[n % capacity];
    Index(*head).store(n + 1, cuda::memory_order_release);
    return true;
  }
};

} // namespace jq::l1
