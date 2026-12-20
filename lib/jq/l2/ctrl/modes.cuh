#pragma once
#include "jq/l1/reconfigure.cuh"
#include "jq/l2/ctrl/bootstrap.cuh"
#include <cuda/atomic>

namespace jq::l2::ctrl {
struct ModeTable {
  const unsigned *entries = nullptr;
  // Prefix words: force (0 auto, 1 compute, 2 stream), lookahead,
  // switch cost, Q16 multiplier. Each (N,S) has a signed benefit.
  __device__ unsigned choose(const Lease &first, unsigned current, bool initial) const {
    if (first.variant.paired())
      return 1;
    if (!entries)
      return 0;
    if (entries[0])
      return entries[0] - 1;
    auto gain = [&](const TileChoice &v) { return int(entries[4 + v.code()]); };
    long long score = int64_t(gain(first.variant)) * min(entries[1], first.end - first.begin);
    auto threshold = Cost(entries[2]) * entries[3];
    return initial || (Cost(score < 0 ? -score : score) << 16) > threshold ? unsigned(score > 0)
                                                                           : current;
  }
};

struct ModeState {
  unsigned active, desired, pending;
  using Ref = cuda::atomic_ref<unsigned, cuda::thread_scope_block>;
  __device__ void init(unsigned mode) {
    active = desired = mode;
    pending = 0;
  }
  __device__ void drain() { Ref(pending).store(1, cuda::memory_order_release); }
  __device__ bool requested() { return Ref(pending).load(cuda::memory_order_acquire); }
};
} // namespace jq::l2::ctrl
