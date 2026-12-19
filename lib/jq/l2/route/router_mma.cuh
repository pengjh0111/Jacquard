#pragma once
#include "jq/l0/fence.cuh"
#include "jq/l0/sync.cuh"
#include "jq/l1/rows.cuh"
#include "jq/l2/mma/mma_step.cuh"
#include "jq/l2/xform/epi_store_f32.cuh"

namespace jq::l2::route {
template <class T> struct RouterMma {
  static constexpr reg::OpTraits kTraits{.name = "router_mma",
                                         .cls = "route",
                                         .header = "jq/l2/route/router_mma.cuh",
                                         .cpp = "jq::l2::route::RouterMma",
                                         .requirements = R"({"mma.family":"warpgroup_async"})",
                                         .params = R"({"T":["bf16"]})",
                                         .implements = "jq_warp.router.mma",
                                         .templ = "T"};
  static constexpr int M = 64, N = 8, K = swizzleSpanBytes / sizeof(T);
  alignas(1024) uint8_t panel[2][(M + N) * swizzleSpanBytes];

  __device__ __forceinline__ void run(const T *x, const T *w, float *logits, int hidden,
                                      int experts, int valid, int stride, int split, int splits,
                                      int work, int workers, unsigned barrier) {
    auto thread = threadIdx.x % threadsPerGroup;
    int rows = (experts + M - 1) / M;
    int first = hidden / K * split / splits, last = hidden / K * (split + 1) / splits;
    for (int i = work; i < rows * ((valid + N - 1) / N); i += workers) {
      int token = i / rows * N, row = i % rows * M;
      mma::MmaStep<T, M, 1, N> chain;
      chain.zero();
      chain.fence();
      l0::wgmma_fence();
#pragma unroll 1
      for (int page = first; page < last; ++page) {
        auto p = panel[page % 2];
        for (int j = thread; j < (M + N) * swizzleSpanBytes / copyChunkBytes;
             j += threadsPerGroup) {
          int r = j / 8, chunk = j % 8;
          bool input = r >= M;
          int index = input ? token + (r - M) : row + r;
          bool live = index < (input ? valid : experts);
          uint4 data{};
          if (live)
            data = *reinterpret_cast<const uint4 *>((input ? x : w) + index * hidden + page * K +
                                                    chunk * 8);
          *reinterpret_cast<uint4 *>(p + sw128_offset(r, chunk)) = data;
        }
        l0::fence_proxy_async_shared();
        l0::named_bar_sync(barrier, threadsPerGroup);
        chain.step(p, p + M * swizzleSpanBytes);
        l0::wgmma_wait<1>();
        chain.fence();
      }
      l0::wgmma_wait<0>();
      chain.fence();
      xform::EpiStoreF32<M, N>::run(chain.acc[0], 0, logits + split * stride * experts, experts,
                                    Dense{token}, min(valid - token, N), row, experts);
      l0::named_bar_sync(barrier, threadsPerGroup);
    }
  }
};
} // namespace jq::l2::route
