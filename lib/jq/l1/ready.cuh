#pragma once
#include <cstdint>
#include <cuda/atomic>

namespace jq::l1 {
enum class WorkKind : uint8_t { route, select, wload, aload, permute, chain, combine, control };
struct alignas(16) Item {
  uint64_t key;
  uint32_t lease;
  uint32_t event, target;
  uint16_t expert, block, row, page, pages;
  uint8_t variant;
  WorkKind kind;
};
static_assert(sizeof(Item) == 32);

// One sorted queue per executor class and chain variant. Single-attempt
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
      while (i && items[i - 1].key > item.key) {
        items[i] = items[i - 1];
        --i;
      }
      items[i] = item;
    }
    unlock();
    return space;
  }

  template <bool AdvancePages = false, class Predicate>
  __device__ bool take(unsigned scan, Predicate eligible, Item &result) {
    if (!tryLock())
      return false;
    bool found = false;
    for (unsigned i = 0; i < count && i < scan; ++i) {
      if (!eligible(items[i]))
        continue;
      result = items[i];
      // Keep one cursor per chain and operand. Advance it under the same
      // lock as the successful page reservation.
      if constexpr (AdvancePages) {
        if (result.pages > 1) {
          ++items[i].page;
          --items[i].pages;
          unlock();
          return true;
        }
      }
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
