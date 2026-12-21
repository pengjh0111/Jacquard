#pragma once
#include "jq/l0/control.cuh"
#include "jq/l2/ctrl/expert.cuh"
#include "jq/l2/route/router_mma.cuh"
#include "jq/l2/route/router_rows.cuh"
#include "jq/l2/route/topk_select.cuh"

namespace jq::l2::ctrl {
__device__ __forceinline__ void stamp(const KernelParams &p, unsigned slot) {
  if (p.timestamps && !threadIdx.x)
    p.timestamps[blockIdx.x * timestampCount + slot] = l0::globaltimer_ns();
}
template <class C> struct Opening {
  using T = typename C::Element;
  static constexpr unsigned units = C::threads / warpSize;
  struct Empty {};
  using Scratch = std::conditional_t<C::internal && C::routeMma, route::RouterMma<T>, Empty>;
  Scratch panels[C::threads / threadsPerGroup];

  __device__ static void prefetch(const KernelParams &p) {
    unsigned index = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned stride = blockDim.x * gridDim.x;
    if constexpr (C::internal) {
      auto *ptr = static_cast<const char *>(p.weights[p.layer * C::numWeights + C::router]);
      for (unsigned i = index; i < C::experts; i += stride)
        Bootstrap::Prefetch{ptr + i * C::hidden * sizeof(T), C::hidden * sizeof(T)}.issue();
    }
    if constexpr (C::prefix) {
      auto *ptr = static_cast<const char *>(p.weights[p.layer * C::numWeights + C::up]);
      for (unsigned i = index; i < C::experts * 64; i += stride) {
        auto row = uint64_t(i / 64) * 2 * C::intermediate + i % 64;
        Bootstrap::Prefetch{ptr + row * C::hidden * sizeof(T), C::prefix * C::pageK * sizeof(T)}
            .issue();
      }
    }
  }

  __device__ __forceinline__ void run(const KernelParams &p, l1::Counters counters, float *logits,
                                      unsigned *pairs, unsigned *targets, int valid
#ifdef JQ_KERNEL_TRACE
                                      ,
                                      TraceWriter &trace
#endif
  ) {
    auto plan = C::route(valid);
    auto *x = static_cast<const T *>(p.x);
    auto *ids = p.topk_ids;
    auto *weights = p.topk_weights;
    if constexpr (C::internal) {
      auto *router = static_cast<const T *>(p.weights[p.layer * C::numWeights + C::router]);
      unsigned width = plan.mma ? threadsPerGroup : warpSize;
      auto group = threadIdx.x / width;
      unsigned index = (blockIdx.x * blockDim.x + threadIdx.x) / width;
      unsigned total = gridDim.x * (blockDim.x / width);
      for (unsigned job = index; job < max(total, unsigned(plan.splits)); job += total) {
        unsigned split = job % plan.splits;
        auto work = job / plan.splits;
        auto workers = (max(total, unsigned(plan.splits)) + plan.splits - 1 - split) / plan.splits;
        if (plan.mma) {
          if constexpr (C::routeMma)
            panels[group].run(x, router, logits, C::hidden, C::experts, valid, p.tokens, split,
                              plan.splits, work, workers, group + 1);
        } else
          route::RouterRows<T>::run(x, router, logits + split * p.tokens * C::experts, C::hidden,
                                    C::experts, valid, 0, C::experts, work, workers,
                                    (C::hidden / 8) * split / plan.splits * 8,
                                    (C::hidden / 8) * (split + 1) / plan.splits * 8);
      }
      __syncthreads();
#ifdef JQ_KERNEL_TIMING
      timing::cta(20);
#endif

      if (!threadIdx.x)
        counters.arrive_last(C::logitsDone, 1, gridDim.x);
      while (!counters.ready(C::logitsDone, gridDim.x)) {
      }
    }
#ifdef JQ_KERNEL_TRACE
    trace.mark(10);
#endif
#ifdef JQ_KERNEL_TIMING
    timing::cta(21);
#endif
    stamp(p, 2);
    route::TokenLists lists{counters.base + C::counts, pairs, C::maxTokens, counters,
                            C::selectDone};
    unsigned first = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    for (unsigned token = first; token < unsigned(p.tokens); token += gridDim.x * units) {
      auto lane = threadIdx.x % warpSize;
      unsigned assigned = C::topK;
      if constexpr (!C::internal) {
        int id = lane < C::topK && token < valid ? ids[token * C::topK + lane] : -1;
        // Each expert owns at most one entry per token. Check before
        // append so neither the histogram nor its fixed stride can overflow.
        unsigned same = __match_any_sync(fullWarpMask, id);
        if (id < -1 || id >= int(C::experts) || (id >= 0 && (same & (same - 1)))) {
#ifdef JQ_KERNEL_DEBUG
          DebugState{p.debug}.fail(FailureKind::routeId, token * C::topK + lane, C::experts, id,
                                   l0::globaltimer_ns());
#else
          __trap();
#endif
        }
        assigned = __popc(__ballot_sync(fullWarpMask, id >= 0));
      }
      if (!lane)
        targets[token] = assigned + unsigned(C::sharedIntermediate > 0);
      if ((!assigned && !C::sharedIntermediate) || token >= valid)
        for (unsigned h = lane; h < C::hidden; h += warpSize)
          static_cast<T *>(p.out)[token * C::hidden + h] = T(0.f);
      route::TopkSelect<16, 32>::template select<typename C::Logit, C::internal>(
          plan.splits, logits, ids, weights, token, token + 1, valid, p.tokens, C::experts, C::topK,
          C::renorm, lists);
    }
#ifdef JQ_KERNEL_TRACE
    if (!(threadIdx.x % warpSize) && first < unsigned(p.tokens)) {
      trace.start();
      trace.emit(17);
    }
#endif
#ifdef JQ_KERNEL_TIMING
    timing::mark(22);
#endif
    while (!counters.ready(C::selectDone, p.tokens)) {
    }
#ifdef JQ_KERNEL_TRACE
    trace.mark(11);
#endif
#ifdef JQ_KERNEL_TIMING
    timing::cta(23);
#endif
    stamp(p, 3);
  }
};
} // namespace jq::l2::ctrl
