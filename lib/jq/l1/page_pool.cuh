#pragma once
#include "jq/common/types.cuh"
#include "jq/l0/mbarrier.cuh"
#include <cuda/atomic>

namespace jq::l1 {
// The index is a storage unit, not a byte address. Each page in an allocation
// has a stable first unit, which owns its two barriers for the entire fragment.
struct PageWindow {
  unsigned base, stride, phases;
  __device__ explicit operator bool() const { return stride != 0; }
  __device__ unsigned slot(unsigned i) const { return base + stride * i; }
  template <unsigned Depth> __device__ unsigned phase(unsigned page) const {
    return ((phases >> (page % Depth)) ^ (page / Depth)) & 1u;
  }
};

template <unsigned Units> struct PagePool {
  using Bits = unsigned long long;
  using Free = cuda::atomic_ref<Bits, cuda::thread_scope_block>;
  static_assert(Units > 0 && Units <= 64);
  Bits freeUnits;
  uint64_t full[Units], empty[Units];
  unsigned phase[Units];

  __device__ static constexpr Bits mask(unsigned n) { return n ? ~Bits(0) >> (64 - n) : 0; }

  template <unsigned Full = warpSize + 1, unsigned Empty = 2 * warpsPerGroup, unsigned Initial = 0>
  __device__ void init() {
    if (!threadIdx.x)
      freeUnits = mask(Units);
    for (unsigned i = threadIdx.x; i < Units; i += blockDim.x) {
      phase[i] = Initial;
      l0::mbar_init(full + i, Full);
      l0::mbar_init(empty + i, Empty);
    }
    l0::fence_mbar_init();
  }

  // One CAS covers the whole contiguous run. Keeping the first reserve
  // units together prevents external fragmentation of the oldest window.
  template <unsigned Depth>
  __device__ PageWindow acquire(unsigned stride, unsigned reserve, bool oldest) {
    static_assert(Depth > 0 && Depth <= 32);
    unsigned n = Depth * stride;
    if (!stride || n > Units)
      return {};
    Free ref(freeUnits);
    auto bits = ref.load(cuda::memory_order_relaxed);
    auto eligible = oldest ? bits : bits & ~mask(reserve);
    if (__popcll(eligible) < n)
      return {};
    unsigned start;
    auto needed = mask(n);
    do {
      if (!eligible)
        return {};
      start = __ffsll(eligible) - 1;
      if (start + n > Units)
        return {};
      auto absent = (~(eligible >> start)) & needed;
      if (!absent)
        break;
      eligible &= ~mask(start + __ffsll(absent));
    } while (true);
    if (!ref.compare_exchange_strong(bits, bits & ~(needed << start), cuda::memory_order_acquire,
                                     cuda::memory_order_relaxed))
      return {};
    PageWindow w{start, stride, 0};
#pragma unroll
    for (unsigned i = 0; i < Depth; ++i)
      w.phases |= phase[w.slot(i)] << i;
    return w;
  }

  // A cancelled grant returns an unused window with pages=0. A completed
  // one waits only on its own last uses. No phase changes on unused slots.
  template <unsigned Depth> __device__ void release(PageWindow w, unsigned pages) {
#pragma unroll
    for (unsigned i = 0; i < Depth; ++i) {
      if (i < pages) {
        unsigned uses = 1 + (pages - 1 - i) / Depth;
        auto slot = w.slot(i);
        auto next = ((w.phases >> i) ^ uses) & 1u;
        l0::mbar_wait_parity(empty + slot, next ^ 1);
        phase[slot] = next;
      }
    }
    Free(freeUnits).fetch_or(mask(Depth * w.stride) << w.base, cuda::memory_order_release);
  }
};
} // namespace jq::l1
