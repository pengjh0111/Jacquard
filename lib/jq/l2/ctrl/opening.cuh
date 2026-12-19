#pragma once
#include "jq/l0/control.cuh"
#include "jq/l2/ctrl/expert.cuh"
#include "jq/l2/route/router_rows.cuh"
#include "jq/l2/route/topk_select.cuh"

namespace jq::l2::ctrl {
template <class C> struct Opening {
  using T = typename C::Element;
  static constexpr unsigned units = C::threads / warpSize;
  WorkQueues<units> queue;
  Selection mail[units];
  unsigned remaining;

  __device__ static void prefetch(KernelParams p) {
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

  template <WorkKind Kind, class Run>
  __device__ __forceinline__ void stage(unsigned mask, unsigned scan, unsigned size, Run run
#ifdef JQ_KERNEL_TRACE
                                        ,
                                        TraceWriter &trace
#endif
  ) {
    if (!threadIdx.x) {
      queue.init();
      remaining = size;
      for (unsigned i = 0; i < size; ++i) {
        Item item{};
        item.kind = Kind;
        item.key = i;
        queue.publish(item);
      }
    }
    __syncthreads();
    while (true) {
#ifdef JQ_KERNEL_TRACE
      trace.start();
#endif
      auto s = broadcast<warpSize>(mail[threadIdx.x / warpSize], 0, [&]() {
        Selection job{};
        if (!atomicAdd(&remaining, 0u))
          job.stop = true;
        else
          job = queue.select(mask & capability(Kind), scan, [](Item, Ticket &) { return true; });
        return job;
      });
      if (s.stop)
        break;
      if (s.found) {
#ifdef JQ_KERNEL_TRACE
        trace.dispatch = clock64() - trace.cycle;
#endif
        run(unsigned(s.item.key));
#ifdef JQ_KERNEL_TRACE
        if (threadIdx.x % warpSize == 0)
          trace.emit(unsigned(Kind), s.item);
#endif
        __syncwarp();
        if (threadIdx.x % warpSize == 0)
          atomicSub(&remaining, 1u);
      }
    }
    __syncthreads();
  }

  __device__ __forceinline__ void run(KernelParams p, l1::Counters counters, float *logits,
                                      unsigned *pairs, unsigned *targets, unsigned mask,
                                      unsigned scan, int valid
#ifdef JQ_KERNEL_TRACE
                                      ,
                                      TraceWriter &trace
#endif
  ) {
    auto *x = static_cast<const T *>(p.x);
    auto *ids = p.topk_ids;
    auto *weights = p.topk_weights;
    if constexpr (C::internal) {
      auto *router = static_cast<const T *>(p.weights[p.layer * C::numWeights + C::router]);
      stage<WorkKind::route>(
          mask, scan, units,
          [&](unsigned i) {
            route::RouterRows<T>::run(x, router, logits, C::hidden, C::experts, valid, 0,
                                      C::experts, blockIdx.x + i * gridDim.x, gridDim.x * units);
          }
#ifdef JQ_KERNEL_TRACE
          ,
          trace
#endif
      );
      if (!threadIdx.x)
        counters.arrive_last(C::logitsDone, 1, gridDim.x);
      while (!counters.ready(C::logitsDone, gridDim.x)) {
      }
    }
#ifdef JQ_KERNEL_TRACE
    trace.mark(10);
#endif
    route::TokenLists lists{counters.base + C::counts, pairs, C::maxTokens, counters,
                            C::selectDone};
    unsigned count = (p.tokens + gridDim.x - 1 - blockIdx.x) / gridDim.x;
    stage<WorkKind::select>(
        mask, scan, min(count, units),
        [&](unsigned i) {
          for (unsigned token = blockIdx.x + i * gridDim.x; token < unsigned(p.tokens);
               token += gridDim.x * units) {
            auto lane = threadIdx.x % warpSize;
            unsigned assigned = C::topK;
            if constexpr (!C::internal) {
              int id = lane < C::topK && token < valid ? ids[token * C::topK + lane] : -1;
#ifdef JQ_KERNEL_DEBUG
              if (id < -1 || id >= C::experts)
                DebugState{p.debug}.fail(FailureKind::routeId, token * C::topK + lane, C::experts,
                                         id, l0::globaltimer_ns());
#endif
              assigned = __popc(__ballot_sync(fullWarpMask, id >= 0));
            }
            if (!lane)
              targets[token] = assigned + unsigned(C::sharedIntermediate > 0);
            if ((!assigned && !C::sharedIntermediate) || token >= valid)
              for (unsigned h = lane; h < C::hidden; h += warpSize)
                static_cast<T *>(p.out)[token * C::hidden + h] = T(0.f);
            route::TopkSelect<16, 32>::template select<typename C::Logit, 1, C::internal>(
                logits, ids, weights, token, token + 1, valid, p.tokens, C::experts, C::topK,
                C::renorm, lists);
          }
        }
#ifdef JQ_KERNEL_TRACE
        ,
        trace
#endif
    );
    while (!counters.ready(C::selectDone, p.tokens)) {
    }
#ifdef JQ_KERNEL_TRACE
    trace.mark(11);
#endif
  }
};
} // namespace jq::l2::ctrl
