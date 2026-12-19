#pragma once
#include "jq/l2/ctrl/dispatch.cuh"
#include "jq/l2/mem/gather_rows.cuh"
#include "jq/l2/mem/tma_page.cuh"
#include "jq/l2/mem/tma_rows.cuh"
#include "jq/l2/mma/mma_step.cuh"
#include "jq/l2/xform/epi_swiglu_store.cuh"
#include "jq/l2/xform/epi_weighted_slot.cuh"
#include "jq/l2/xform/partial.cuh"

namespace jq::l2::ctrl {
template <class T> struct ExpertData {
  const T *x;
  T *h;
  const uint32_t *pairs;
  const float *weights;
  float *slots, *partials;
  const CUtensorMap *up, *down, *hidden;
  route::CombineUnit<T> combine;
  unsigned hBase, cutBase;
};

template <class Config> struct ExpertStorage {
  Dispatch<Config::capacity, Config::depth> dispatch;
  l1::Pool<Config::slots> weight;
  l1::Pool<Config::actSlots> activation;
  Selection mail[Config::threads / warpSize];
  unsigned winners[Config::threads / threadsPerGroup];
  alignas(1024) uint8_t w[Config::slots * Config::weightBytes];
  alignas(1024) uint8_t a[Config::actSlots * Config::actBytes];
  __device__ void init(DispatchContext context) {
    weight.init(Config::slots);
    activation.init(Config::actSlots, warpSize);
    dispatch.init(context);
  }
};

template <class C> struct Expert {
  using T = typename C::Element;
  ExpertData<T> data;
  DispatchContext context;
  ExpertStorage<C> &sm;
  unsigned scan;
  static constexpr int rows = 64, bk = swizzleSpanBytes / sizeof(T), panels = C::pageK / bk;
  static_assert(C::pageK % bk == 0);
  static_assert(C::reserve >= C::inflight + 1 && C::reserveAct >= C::inflight + 1);
  static_assert(C::slots > C::reserve && C::actSlots > C::reserveAct);
  static_assert(C::capacity == 1 || (C::slots >= C::capacity * C::depth + C::reserve &&
                                     C::actSlots >= C::capacity * C::depth + C::reserveAct));

  __device__ __forceinline__ Selection select(unsigned mask) {
    return sm.dispatch.select(
        mask, scan, sm.weight, sm.activation, C::reserve, C::reserveAct, [&](Item item) {
          return !item.target || context.counters.ready(data.hBase + item.event, item.target);
        });
  }

  __device__ CsrPairs pairs(const Lease &l) {
    return {int(l.expert * C::maxTokens + l.block * l.variant.width), data.pairs, C::topK};
  }
  template <int S> __device__ __forceinline__ void wload(Selection job) {
    static_assert(C::weightBytes >= S * rows * C::pageK * sizeof(T));
    auto item = job.item;
    auto t = job.ticket;
    auto &l = sm.dispatch.fragment(item).lease;
    auto bar = sm.weight.expect(t, S * rows * C::pageK * sizeof(T));
    mem::TmaPage<T, rows * S, C::pageK>::template issue<rows>(
        sm.w + t.slot * C::weightBytes, l.projection ? data.down : data.up, bar,
        (int(item.expert) * l.rows + item.row) * rows * S, item.page * C::pageK);
  }

  template <int N> __device__ __forceinline__ void aload(Selection job) {
    static_assert(C::actBytes >= N * C::pageK * sizeof(T));
    auto &l = sm.dispatch.fragment(job.item).lease;
    auto dst = sm.a + job.ticket.slot * C::actBytes;
    auto bar = sm.activation.full + job.ticket.slot;
    if (l.projection) {
      mem::TmaRows<T, N, C::pageK>::issue(dst, data.hidden + l.count - 1, bar, l.offset,
                                          job.item.page * C::pageK, l.count);
    } else {
      mem::GatherRows<T, N, bk>::template issue<panels>(dst, data.x, C::hidden, CsrTokens{pairs(l)},
                                                        l.count, job.item.page, bar);
    }
  }

  template <int N, int S, class Help>
  __device__ __forceinline__ void chain(Selection job, Help help) {
    auto item = job.item;
    auto &fragment = sm.dispatch.fragment(item);
    auto &l = fragment.lease;
    unsigned group = threadIdx.x / threadsPerGroup, barrier = group + 1;
    mma::MmaStep<T, rows, S, N> math;
    sm.dispatch.pages(item).template execute<C::inflight, panels>(
        math, item, sm.weight, sm.activation, sm.w, C::weightBytes, sm.a, C::actBytes, help);
    bool tail = true;
    if (fragment.part.target > 1) {
      // Each compact block starts at a distinct token offset. Add a
      // padding allowance for the last partial vector of every expert.
      unsigned row = (l.projection ? C::upRows : 0) + item.row * S;
      auto tile = uint64_t(l.offset + l.expert * (C::maxWidth - 1)) * (C::upRows + C::downRows);
      auto ptr = data.partials + (tile + row * N) * rows * C::maxParts;
      unsigned event = data.cutBase + l.offset * (C::upRows + C::downRows) + row;
      xform::LastArrival merge{ptr, context.counters, event, int(barrier), sm.winners + group};
      tail = merge.merge(fragment.part.index, fragment.part.target, math.acc);
    }
    if (tail) {
      if (!l.projection) {
        xform::EpiSwiGLUStore<T, rows, N>::finish(math.acc, data.h, C::intermediate,
                                                  Dense{int(l.offset)}, l.count, item.row);
        // Publish ordinary stores to the async proxy before the h event.
        asm volatile("fence.proxy.async.global;" ::: "memory");
        l0::named_bar_sync(barrier, threadsPerGroup);
        if (threadIdx.x % threadsPerGroup == 0)
          context.counters.arrive_last(data.hBase + l.offset, 1, l.rows);
      } else {
        xform::EpiWeightedSlot<rows, S, N>::run(math.acc, pairs(l), l.count, item.row, data.weights,
                                                data.slots, data.combine, barrier, []() {});
      }
    }
    l0::named_bar_sync(barrier, threadsPerGroup);
    if (threadIdx.x % threadsPerGroup == 0)
      fragment.finish();
  }

  // The mode supplies executor shape. Both forms acquire work through
  // select(). One election covers the whole decision including shutdown.
  template <int Threads, class Log>
  __device__ __forceinline__ void run(unsigned mask, unsigned spin, Log log) {
    unsigned barrier = threadIdx.x / threadsPerGroup + 1;
    auto &mail = sm.mail[(threadIdx.x / Threads) * (Threads / warpSize)];
    unsigned total = context.bootstrap.lines[2 * context.bootstrap.params.experts - 1].leases;
    auto choose = [&]() {
      if (context.counters.ready(context.globalDone, total)) {
        Selection stop{};
        stop.stop = true;
        return stop;
      }
      constexpr auto chainMask = capability(WorkKind::chain);
      return select(mask & (Threads == threadsPerGroup ? chainMask : ~chainMask));
    };
    while (true) {
      auto job = broadcast<Threads>(mail, barrier, choose);
      if (job.stop)
        break;
      if (!job.found) {
        __nanosleep(spin);
        continue;
      }
      auto load = [&](Selection request) {
        C::visit(request.item.variant, [&]<int N, int S>() { wload<S>(request); });
      };
      if constexpr (Threads == threadsPerGroup) {
        C::visit(job.item.variant, [&]<int N, int S>() {
          chain<N, S>(job, [&]() {
            if (mask & capability(WorkKind::wload)) {
              auto extra = select(capability(WorkKind::wload));
              if (extra.found)
                load(extra);
            }
          });
        });
      } else {
        switch (job.item.kind) {
        case WorkKind::wload:
          if (!(threadIdx.x % warpSize))
            load(job);
          break;
        case WorkKind::aload:
          C::visit(job.item.variant, [&]<int N, int S>() { aload<N>(job); });
          break;
        case WorkKind::control:
          if (!(threadIdx.x % warpSize))
            sm.dispatch.control(context, job.item, log);
          break;
        default:
          __trap();
        }
      }
    }
  }
};
} // namespace jq::l2::ctrl
