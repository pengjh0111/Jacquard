#pragma once
#include "jq/l0/policy.cuh"
#include "jq/l1/counters.cuh"
#include "jq/l1/rows.cuh"
#include "jq/registry/traits.h"

namespace jq::l2::mem {
struct Permute {
  static constexpr reg::OpTraits kTraits{.name = "permute",
                                         .cls = "mem",
                                         .header = "jq/l2/mem/permute.cuh",
                                         .cpp = "jq::l2::mem::Permute",
                                         .requirements = R"({"copy.tma":true})",
                                         .implements = "jq_warp.permute",
                                         .templ = ""};

  template <int H, class T>
  __device__ static void run(T *dst, const T *src, CsrTokens rows, unsigned count,
                             l1::Counters counters, unsigned done) {
    constexpr unsigned chunks = H * sizeof(T) / sizeof(uint4);
    static_assert(H * sizeof(T) % sizeof(uint4) == 0);
    unsigned lane = threadIdx.x % warpSize;
    auto policy = l0::evict_last();
    for (unsigned i = lane; i < count * chunks; i += warpSize) {
      auto x = reinterpret_cast<const uint4 *>(src)[rows.row(i / chunks) * chunks + i % chunks];
      auto ptr = reinterpret_cast<uint4 *>(dst) + i;
      asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(ptr), "r"(x.x),
                   "r"(x.y), "r"(x.z), "r"(x.w), "l"(policy)
                   : "memory");
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __syncwarp();
    if (!lane)
      counters.notify(done);
  }
};
} // namespace jq::l2::mem
