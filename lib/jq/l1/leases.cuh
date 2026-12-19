#pragma once
#include <cstdint>
#include <cuda/atomic>

namespace jq::l1 {
// One controller publishes to each destination. Monotonic positions let
// the reader distinguish empty from full across the physical wrap.
struct Inbox {
  using Index = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;
  uint32_t *data, capacity, *head, *tail;
  __device__ bool space() const {
    auto n = Index(*tail).load(cuda::memory_order_relaxed);
    return n - Index(*head).load(cuda::memory_order_acquire) < capacity;
  }
  __device__ bool publish(uint32_t lease) const {
    if (!space())
      return false;
    auto n = Index(*tail).load(cuda::memory_order_relaxed);
    data[n % capacity] = lease;
    Index(*tail).store(n + 1, cuda::memory_order_release);
    return true;
  }
  __device__ bool receive(uint32_t &lease) const {
    auto n = Index(*head).load(cuda::memory_order_relaxed);
    if (n == Index(*tail).load(cuda::memory_order_acquire))
      return false;
    lease = data[n % capacity];
    Index(*head).store(n + 1, cuda::memory_order_release);
    return true;
  }
};

// Lease numbers follow global key order. The local control item serializes
// inbox insertion with cursor updates. Issued entries form an immutable prefix.
struct Leases {
  uint32_t *ids, capacity, size, expand, issue, page;
  __device__ bool insert(uint32_t id) {
    if (size == capacity || (issue && ids[issue - 1] >= id))
      return false;
    auto i = size;
    while (i > issue && ids[i - 1] > id)
      --i;
    if (i > issue && ids[i - 1] == id)
      return false;
    for (auto j = size; j > i; --j)
      ids[j] = ids[j - 1];
    ids[i] = id;
    ++size;
    if (i < expand)
      expand = i;
    return true;
  }
};
} // namespace jq::l1
