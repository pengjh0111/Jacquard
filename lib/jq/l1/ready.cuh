#pragma once
#include <cstdint>
#include <cuda/atomic>

namespace jq::l1 {
enum class WorkKind : uint8_t { feed = 4, chain, combine, control };
struct alignas(16) Item {
  uint64_t key;
  uint32_t lease;
  uint32_t event, target;
  uint16_t expert, block, row, page, pages;
  uint8_t variant;
  WorkKind kind;
};
static_assert(sizeof(Item) == 32);

// One sorted queue per work kind. Single-attempt
// locking leaves contenders free to inspect a different queue.
template <int Capacity> struct Ready {
  unsigned busy, count;
  Item items[Capacity];
  using Lock = cuda::atomic_ref<unsigned, cuda::thread_scope_block>;
  __device__ void init() { busy = count = 0; }
  __device__ bool tryLock() {
    unsigned expected = 0;
    return Lock(busy).compare_exchange_strong(expected, 1, cuda::memory_order_acquire,
                                              cuda::memory_order_relaxed);
  }
  __device__ void unlock() { Lock(busy).store(0, cuda::memory_order_release); }
  __device__ bool push(Item item) {
    if (!tryLock())
      return false;
    bool space = count < Capacity;
    if (space) {
      unsigned i = count++;
      // The frame sequence identifies storage. An incoming lease
      // can have a lower key than an already queued frame.
      auto later = [&](const Item &a) {
        return a.lease > item.lease || (a.lease == item.lease && a.key > item.key);
      };
      while (i && later(items[i - 1])) {
        items[i] = items[i - 1];
        --i;
      }
      items[i] = item;
    }
    unlock();
    return space;
  }

  template <class Predicate> __device__ bool take(unsigned scan, Predicate eligible, Item &result) {
    if (!tryLock())
      return false;
    bool found = false;
    for (unsigned i = 0; i < count && i < scan; ++i) {
      if (!eligible(items[i]))
        continue;
      result = items[i];
      --count;
      for (; i < count; ++i)
        items[i] = items[i + 1];
      found = true;
      break;
    }
    unlock();
    return found;
  }
};
} // namespace jq::l1
