#pragma once

#include "jq/l0/fence.cuh"
#include "jq/l1/page_pool.cuh"
#include "jq/l1/rows.cuh"
#include "jq/l2/mem/gather_rows.cuh"
#include "jq/l2/mem/tma_page.cuh"
#include "jq/l2/mem/tma_rows.cuh"
#include "jq/l2/mma/mma_step.cuh"
#include "jq/l2/mma/warp_dot.cuh"

namespace jq::l2::mma {

enum class Share { none, weight, activation };
enum class Input { gather, dense, resident };

template <class T, unsigned N, unsigned S, unsigned K, bool TokenM = false,
          Share Sharing = Share::none>
struct Tile {
  static_assert(!TokenM || S == 1);
  static constexpr unsigned panels = K * sizeof(T) / swizzleSpanBytes;
  static constexpr unsigned groups = Sharing == Share::none ? 1 : 2;
  static constexpr unsigned height = TokenM ? N : 64 * S, width = TokenM ? 64 : N;
  static constexpr unsigned rows = height * (Sharing == Share::activation ? 2 : 1);
  static constexpr unsigned tokens = width * (Sharing == Share::weight ? 2 : 1);
  static constexpr unsigned weightBytes = rows * K * sizeof(T), actBytes = tokens * K * sizeof(T);
  static constexpr unsigned pageBytes = weightBytes + actBytes;
  using Math = MmaStep<T, 64, S, N>;

  template <Input Source, class Rows, class Columns = ColumnMap<>> struct Supply {
    const CUtensorMap *weight;
    const T *x;
    const CUtensorMap *dense;
    Rows list;
    unsigned row, offset, len, ld;
    Columns columns{};

    __device__ __forceinline__ void operator()(uint8_t *dst, uint64_t *full, unsigned page) const {
      if (!(threadIdx.x % warpSize)) {
        l0::mbar_arrive_expect_tx(full, weightBytes);
        mem::TmaPage<T, rows, K>::template issue<64>(dst, weight, full, row, page * K);
      }
      if constexpr (Source == Input::gather)
        mem::GatherRows<T, tokens, swizzleSpanBytes / sizeof(T)>::template issue<panels>(
            dst + weightBytes, x, ld, list, len, page, full);
      else if constexpr (Source == Input::dense)
        mem::TmaRows<T, tokens, K>::issue(dst + weightBytes, dense, full, offset, page * K, len, 0,
                                          columns);
      else if (!(threadIdx.x % warpSize))
        l0::mbar_arrive_count<warpSize>(full);
    }
  };

  __device__ __forceinline__ static void step(Math &math, const uint8_t *w, const uint8_t *a,
                                              unsigned half) {
    if constexpr (Sharing == Share::activation)
      w += half * height * swizzleSpanBytes;
    if constexpr (Sharing == Share::weight)
      a += half * width * swizzleSpanBytes;
    if constexpr (TokenM)
      math.template step<panels, tokens, rows>(a, w);
    else
      math.template step<panels, rows, tokens>(w, a);
  }
};

struct PageWait {
#ifdef JQ_KERNEL_TIMING
  uint64_t full, firstMma, lastMma;
#endif

  unsigned first = 0, total = 0;
};

// Page indices are relative to this fragment. Physical K coordinates
// include the first page of a split. The phase advances on each wrap.
template <unsigned Depth> struct Pipe {
  l1::PageWindow window;
  uint64_t *full, *empty;
  uint8_t *base;
  unsigned unitBytes, first, pages;
  __device__ __forceinline__ unsigned slot(unsigned i) const { return window.slot(i % Depth); }
  __device__ __forceinline__ uint8_t *address(unsigned i) const {
    return base + slot(i) * unitBytes;
  }
  template <class Supply> __device__ __forceinline__ void issue(const Supply &s, unsigned i) const {
    s(address(i), full + slot(i), first + i);
  }
  template <class Supply>
  __device__ __forceinline__ void prime(const Supply &s, unsigned from, unsigned end) const {
#pragma unroll 1
    for (unsigned i = from; i < min(end, pages); ++i)
      issue(s, i);
  }
  template <class Supply>
  __device__ __forceinline__ void refill(const Supply &s, unsigned retired) const {
    l0::mbar_wait_parity(empty + slot(retired), window.template phase<Depth>(retired));
    issue(s, retired + Depth);
  }
  template <class Supply>
  __device__ __forceinline__ void feed(const Supply &s, unsigned preissued) const {
    prime(s, preissued, Depth);
#pragma unroll 1
    for (unsigned i = 0; i + Depth < pages; ++i)
      refill(s, i);
  }
  template <unsigned Groups> __device__ __forceinline__ void retire(unsigned i) const {
    if (!(threadIdx.x % warpSize))
      l0::mbar_arrive_count<2 / Groups>(empty + slot(i));
  }

  template <class Shape, unsigned Inflight, bool Delegated, bool Trace = false, bool Dot = false,
            class Supply>
  __device__ __forceinline__ void
  run(typename Shape::Math &math, const Supply &s, unsigned preissued, unsigned half = 0,
      const uint8_t *resident = nullptr, PageWait *wait = nullptr) const {
    static_assert(Depth > Inflight);
    const bool leader = !half && threadIdx.x % threadsPerGroup < warpSize;
    math.zero();
    if constexpr (!Dot) {
      math.fence();
      l0::wgmma_fence();
    }
    if constexpr (!Delegated)
      if (leader)
        prime(s, preissued, Depth);
#pragma unroll 1
    for (unsigned i = 0; i < pages; ++i) {
      unsigned start;
      if constexpr (Trace)
        start = clock();
      l0::mbar_wait_parity(full + slot(i), window.template phase<Depth>(i));
#ifdef JQ_KERNEL_TIMING
      if (wait && !i)
        wait->full = l0::globaltimer_ns();
#endif
      if constexpr (Trace) {
        unsigned elapsed = clock() - start;
        wait->total += elapsed;
        if (!i)
          wait->first = elapsed;
      }
      auto *w = address(i);
      auto *a = resident ? resident + (first + i) * Shape::actBytes : w + Shape::weightBytes;
      l0::fence_proxy_async_shared();
#ifdef JQ_KERNEL_TIMING
      if (wait && !i)
        wait->firstMma = l0::globaltimer_ns();
#endif
      if constexpr (Dot) {
        static_assert(Shape::groups == 1 && Shape::rows == 64 && Shape::tokens == 8);
        WarpDot::step<Shape::panels>(math.acc, w, a);
      } else {
        Shape::step(math, w, a, half);
        l0::wgmma_wait<Inflight>();
        math.fence();
      }
      if (i >= Inflight) {
        retire<Shape::groups>(i - Inflight);
        if constexpr (!Delegated)
          if (leader && i - Inflight + Depth < pages)
            refill(s, i - Inflight);
      }
    }
    if constexpr (Dot) {
      WarpDot::drain(math.acc);
    } else {
      l0::wgmma_wait<0>();
      math.fence();
    }
#ifdef JQ_KERNEL_TIMING
    if (wait)
      wait->lastMma = l0::globaltimer_ns();
#endif

#pragma unroll
    for (unsigned i = 1; i <= Inflight; ++i)
      if (i <= pages)
        retire<Shape::groups>(pages - i);
  }
};
} // namespace jq::l2::mma
