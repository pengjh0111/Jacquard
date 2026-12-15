#pragma once
#include "jq/l0/sync.cuh"
#include "jq/l1/kernel_abi.h"

namespace jq::l2::ctrl {
// Costs are in integer units. A row pays dispatch on its first page and
// epilogue on its last. Entries are indexed by the WGMMA variant (N/8).
struct Prices {
  const unsigned *rows;
  unsigned command;
  __device__ __forceinline__ unsigned page(int variant, bool first) const {
    return rows ? rows[3 * (variant - 1) + int(first)] : 1;
  }
  __device__ __forceinline__ unsigned finish(int variant) const {
    return rows ? rows[3 * (variant - 1) + 2] : 0;
  }
};

struct RowPrices {
  unsigned first, body, tail;
  int blocks, rows;
  bool temporal;
  // Cost before row i in the unshortened expert domain.
  __device__ __forceinline__ unsigned before(int i) const {
    int heads, tails;
    if (temporal) {
      tails = i / blocks;
      heads = tails + int(i % blocks != 0);
    } else {
      heads = min(rows, i);
      tails = max(0, i - (blocks - 1) * rows);
    }
    if (blocks == 1)
      return i * first;
    return heads * first + tails * tail + (i - heads - tails) * body;
  }
};

struct Boundary {
  int page;
  unsigned cost;
  bool cut;
  int other = 0;
};

struct Waterfill {
  const unsigned *load, *cut;
  unsigned *prefix, *workers, *position, *summary;
  unsigned long long *reduction;

  __device__ __forceinline__ static void sync() {
    l0::named_bar_sync(1 + warpsPerGroup, threadsPerGroup);
  }
  template <bool Maximum>
  __device__ __forceinline__ unsigned long long reduce(unsigned long long value) const {
    int warp = threadIdx.x / warpSize, lane = threadIdx.x % warpSize;
    for (int d = warpSize / 2; d; d /= 2) {
      auto peer = __shfl_down_sync(fullWarpMask, value, d);
      value = Maximum ? max(value, peer) : value + peer;
    }
    if (!lane)
      reduction[warp] = value;
    sync();
    value = 0;
#pragma unroll
    for (int i = 0; i < warpsPerGroup; ++i)
      value = Maximum ? max(value, reduction[i]) : value + reduction[i];
    sync();
    return value;
  }

  __device__ __forceinline__ unsigned level(const unsigned *base, int n, unsigned total) const {
    unsigned peak = 0;
    for (int w = threadIdx.x; w < n; w += threadsPerGroup)
      peak = max(peak, base[w]);
    unsigned lo = 0, hi = reduce<true>(peak) + total;
    while (lo < hi) {
      unsigned mid = lo + (hi - lo) / 2;
      unsigned long long offered = 0;
      for (int w = threadIdx.x; w < n; w += threadsPerGroup)
        offered += mid - min(mid, base[w]);
      if (reduce<false>(offered) < total)
        lo = mid + 1;
      else
        hi = mid;
    }
    return lo;
  }
  // Inclusive scan over consecutive stripes, with the four warp totals
  // exchanged through the reduction scratch.
  template <bool Maximum>
  __device__ __forceinline__ void scan(unsigned *values, int n, unsigned limit) const {
    int warp = threadIdx.x / warpSize, lane = threadIdx.x % warpSize;
    auto join = [&](unsigned a, unsigned b) { return Maximum ? max(a, b) : a + min(b, limit - a); };
    unsigned carry = 0;
    for (int start = 0; start < n; start += threadsPerGroup) {
      int i = start + threadIdx.x;
      unsigned x = i < n ? min(limit, values[i]) : 0;
      for (int d = 1; d < warpSize; d *= 2) {
        unsigned prior = __shfl_up_sync(fullWarpMask, x, d);
        if (lane >= d)
          x = join(x, prior);
      }
      if (lane == warpSize - 1)
        reduction[warp] = x;
      sync();
      unsigned part = carry;
#pragma unroll
      for (int w = 0; w < warpsPerGroup; ++w) {
        unsigned v = reduction[w];
        if (w < warp)
          part = join(part, v);
        carry = join(carry, v);
      }
      if (i < n)
        values[i] = join(part, x);
      sync();
    }
  }
};
} // namespace jq::l2::ctrl
