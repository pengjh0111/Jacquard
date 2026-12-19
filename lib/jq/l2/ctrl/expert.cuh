#pragma once
#include "jq/l2/ctrl/dispatch.cuh"
#include "jq/l2/mem/gather_rows.cuh"
#include "jq/l2/mem/permute.cuh"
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
  T *packed = nullptr;
  const CUtensorMap *packedMap = nullptr;
  unsigned permuteDone = 0;
  T *sharedH = nullptr;
  float *sharedOut = nullptr;
  const CUtensorMap *sharedUp = nullptr, *sharedDown = nullptr, *sharedHidden = nullptr;
};

template <class Config> struct ExpertStorage {
  Dispatch<Config::capacity, Config::depth> dispatch;
  l1::Pool<Config::slots> weight;
  l1::Pool<Config::actSlots> activation;
  Selection mail[Config::threads / warpSize];
  unsigned winners[Config::threads / threadsPerGroup];
  alignas(1024) uint8_t w[Config::slots * Config::weightBytes];
  alignas(1024) uint8_t a[Config::actSlots * Config::actBytes];
  alignas(1024) uint8_t resident[Config::residentBytes];
  __device__ void init(DispatchContext context) {
    weight.init(Config::slots);
    activation.init(Config::actSlots, warpSize);
    dispatch.init(context);
  }
};

struct ExpertBinding {
  static constexpr reg::OpTraits kTraits{.name = "worker",
                                         .cls = "ctrl",
                                         .header = "jq/l2/ctrl/expert.cuh",
                                         .cpp = "jq::l2::ctrl::Expert",
                                         .implements = "jq_warp.worker",
                                         .templ = "Config"};
};
template <class C> struct Expert {
  using T = typename C::Element;
  ExpertData<T> data;
  DispatchContext context;
  ExpertStorage<C> &sm;
  unsigned scan;
#ifdef JQ_KERNEL_TRACE
  TraceWriter *trace;
  bool blocked = false;
#endif
#ifdef JQ_KERNEL_DEBUG
  DebugState debug;
  unsigned delay = 0;
#endif
  static constexpr int rows = 64, bk = swizzleSpanBytes / sizeof(T), panels = C::pageK / bk;
  static_assert(C::pageK % bk == 0);
  static_assert(C::reserve >= C::inflight + 1 && C::reserveAct >= C::inflight + 1);
  static_assert(C::slots > C::reserve && C::actSlots > C::reserveAct);
  static_assert(C::capacity == 1 || (C::slots >= C::capacity * C::depth + C::reserve &&
                                     C::actSlots >= C::capacity * C::depth + C::reserveAct));

  __device__ __forceinline__ Selection select(unsigned mask) {
    return sm.dispatch.select(
        mask, scan, sm.weight, sm.activation, C::reserve, C::reserveAct, [&](Item item) {
          bool ready = !item.target || context.counters.ready(data.hBase + item.event, item.target);
          if (sm.dispatch.fragment(item).lease.variant.strategy == Strategy::permute)
            ready = context.counters.ready(data.permuteDone + item.expert, 1);
#ifdef JQ_KERNEL_TRACE
          blocked |= !ready;
#endif
          return ready;
        });
  }

  __device__ bool shared(const Lease &l) const {
    return C::sharedIntermediate && l.expert == context.bootstrap.params.experts;
  }
  __device__ CsrPairs pairs(const Lease &l) {
    return {int(l.expert * C::maxTokens + l.block * l.variant.width), data.pairs, C::topK};
  }
  template <int S> __device__ __forceinline__ void wload(Selection job) {
    static_assert(C::weightBytes >= S * rows * C::pageK * sizeof(T));
    auto item = job.item;
    auto t = job.ticket;
    auto &l = sm.dispatch.fragment(item).lease;
    auto map = l.projection ? data.down : data.up;
    if (shared(l))
      map = l.projection ? data.sharedDown : data.sharedUp;
    auto bar = sm.weight.expect(t, S * rows * C::pageK * sizeof(T));
    mem::TmaPage<T, rows * S, C::pageK>::template issue<rows>(
        sm.w + t.slot * C::weightBytes, map, bar,
        ((shared(l) ? 0 : int(item.expert)) * l.rows + item.row) * rows * S, item.page * C::pageK);
  }

  template <int N> __device__ __forceinline__ void aload(Selection job) {
    static_assert(C::actBytes >= N * C::pageK * sizeof(T));
    auto &l = sm.dispatch.fragment(job.item).lease;
    if (l.variant.strategy == Strategy::resident) {
      for (unsigned page = 0; page < l.pages; ++page)
        mem::GatherRows<T, N, bk>::template issue<panels>(
            sm.resident + page * N * C::pageK * sizeof(T), data.x, C::hidden, CsrTokens{pairs(l)},
            l.count, page, &sm.dispatch.residentFull);
      return;
    }
    auto dst = sm.a + job.ticket.slot * C::actBytes;
    auto bar = sm.activation.full + job.ticket.slot;
    if (l.projection) {
      mem::TmaRows<T, N, C::pageK>::issue(
          dst, (shared(l) ? data.sharedHidden : data.hidden) + l.count - 1, bar, l.offset,
          job.item.page * C::pageK, l.count);
    } else if (l.variant.strategy == Strategy::permute) {
      mem::TmaRows<T, N, C::pageK>::issue(dst, data.packedMap + l.count - 1, bar, l.offset,
                                          job.item.page * C::pageK, l.count);
    } else if (shared(l)) {
      mem::GatherRows<T, N, bk>::template issue<panels>(
          dst, data.x, C::hidden, Dense{int(l.offset)}, l.count, job.item.page, bar);
    } else {
      mem::GatherRows<T, N, bk>::template issue<panels>(dst, data.x, C::hidden, CsrTokens{pairs(l)},
                                                        l.count, job.item.page, bar);
    }
  }

  template <int N, int S, class Log, class Help>
  __device__ __forceinline__ void chain(Selection job, Log log, Help help) {
    auto item = job.item;
    auto &fragment = sm.dispatch.fragment(item);
    auto &l = fragment.lease;
    if (!(threadIdx.x % threadsPerGroup))
      log.chain(fragment);
    unsigned group = threadIdx.x / threadsPerGroup, barrier = group + 1;
    mma::MmaStep<T, rows, S, N> math;
    bool resident = l.variant.strategy == Strategy::resident;
    sm.dispatch.pages(item).template execute<C::inflight, panels>(
        math, item, sm.weight, sm.activation, sm.w, C::weightBytes, resident ? sm.resident : sm.a,
        resident ? N * C::pageK * sizeof(T) : C::actBytes, help, resident
#ifdef JQ_KERNEL_TRACE
        ,
        *trace
#endif
    );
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
        int ld = C::intermediate;
        if constexpr (C::sharedIntermediate)
          if (shared(l))
            ld = C::sharedIntermediate;
        xform::EpiSwiGLUStore<T, rows, N>::finish(math.acc, shared(l) ? data.sharedH : data.h, ld,
                                                  Dense{int(l.offset)}, l.count, item.row);
        // Publish ordinary stores to the async proxy before the h event.
        asm volatile("fence.proxy.async.global;" ::: "memory");
        l0::named_bar_sync(barrier, threadsPerGroup);
        if (threadIdx.x % threadsPerGroup == 0) {
          log.publish(l);
          context.counters.arrive_last(data.hBase + item.event, 1, l.rows);
        }
      } else if (shared(l)) {
        Dense dense{int(l.offset)};
        for (int s = 0; s < S; ++s)
          xform::EpiStoreF32<rows, N>::run(math.acc[s], s, data.sharedOut, C::hidden, dense,
                                           l.count, item.row * S * rows, C::hidden);

      } else {
        xform::EpiWeightedSlot<rows, S, N>::run(math.acc, pairs(l), l.count, item.row, data.weights,
                                                data.slots, C::hidden);
      }
    }
    l0::named_bar_sync(barrier, threadsPerGroup);
    if (threadIdx.x % threadsPerGroup == 0) {
      if (tail && l.projection) {
        item.kind = WorkKind::combine;
        sm.dispatch.enqueue(item);
      } else
        fragment.finish();
    }
  }

  __device__ __forceinline__ void load(Selection request) {
    C::visit(request.item.variant, [&]<int N, int S>() { wload<S>(request); });
  }

  // Keep every specialization of the call operator inline, including
  // the widest accumulators when all activation strategies are enabled.
  template <class Log> struct ChainJob {
    Expert *self;
    Selection job;
    Log log;
    unsigned mask;
    template <int N, int S> __device__ __forceinline__ void operator()() {
      self->template chain<N, S>(job, log, [&]() {
        if (mask & capability(WorkKind::wload)) {
          auto extra = self->select(capability(WorkKind::wload));
          if (extra.found)
            self->load(extra);
        }
      });
    }
  };
  // The mode supplies executor shape. Both forms acquire work through
  // select(). One election covers the whole decision including shutdown.
  template <int Threads, class Log>
  __device__ __forceinline__ void run(unsigned mask, unsigned spin, Log log) {
    unsigned barrier = threadIdx.x / threadsPerGroup + 1;
    auto &mail = sm.mail[(threadIdx.x / Threads) * (Threads / warpSize)];
    unsigned total = context.bootstrap.staticCount() +
                     context.bootstrap.lines[2 * context.bootstrap.params.experts - 1].leases;
    auto choose = [&]() {
      if (sm.dispatch.mode.requested() || context.counters.ready(context.globalDone, total)) {
        Selection stop{};
        stop.stop = true;
        return stop;
      }
      constexpr auto chainMask = capability(WorkKind::chain);
      return select(mask & (Threads == threadsPerGroup ? chainMask : ~chainMask));
    };
#ifdef JQ_KERNEL_DEBUG
    auto begin = l0::globaltimer_ns();
#endif
    while (true) {
#ifdef JQ_KERNEL_DEBUG
      auto now = l0::globaltimer_ns();
      if (now - begin > debug.timeoutNs && !(threadIdx.x % Threads)) {
        auto count = l0::ld_acquire_gpu(context.counters.base + context.globalDone);
        debug.fail(FailureKind::event, context.globalDone, total, count, now);
      }
#endif
#ifdef JQ_KERNEL_TRACE
      trace->start();
      blocked = false;
#endif
      auto job = broadcast<Threads>(mail, barrier, choose);
      if (job.stop) {
#ifdef JQ_KERNEL_TRACE
        if (!(threadIdx.x % Threads) && !sm.dispatch.mode.requested())
          trace->emit(13, {}, Threads / warpSize);
#endif
        break;
      }
      if (!job.found) {
        __nanosleep(spin);
#ifdef JQ_KERNEL_TRACE
        (blocked ? trace->event : trace->idle) += clock64() - trace->cycle;
#endif
        continue;
      }
#ifdef JQ_KERNEL_DEBUG
      if (delay) {
        unsigned seed = unsigned(clock64()) ^ unsigned(job.item.key) ^ blockIdx.x;
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        __nanosleep(__shfl_sync(fullWarpMask, seed, 0) % (delay + 1));
      }
#endif
#ifdef JQ_KERNEL_TRACE
      trace->dispatch = clock64() - trace->cycle;
      bool useful = true;
#endif
      if constexpr (Threads == threadsPerGroup) {
        C::visit(job.item.variant, ChainJob<Log>{this, job, log, mask});
      } else {
        switch (job.item.kind) {
        case WorkKind::wload:
          if (!(threadIdx.x % warpSize))
            load(job);
          break;
        case WorkKind::aload:
          C::visit(job.item.variant, [&]<int N, int S>() { aload<N>(job); });
          break;
        case WorkKind::permute: {
          auto &l = sm.dispatch.fragment(job.item).lease;
          mem::Permute::run<C::hidden>(data.packed + l.offset * C::hidden, data.x,
                                       CsrTokens{pairs(l)}, context.bootstrap.counts[l.expert],
                                       context.counters, data.permuteDone + l.expert);
          break;
        }
        case WorkKind::combine: {
          auto &fragment = sm.dispatch.fragment(job.item);
          auto &l = fragment.lease;
          if (shared(l))
            data.combine.arrive(Dense{int(l.offset)}, l.count, job.item.row);
          else
            data.combine.arrive(CsrTokens{pairs(l)}, l.count, job.item.row);
          __syncwarp();
          if (!(threadIdx.x % warpSize))
            fragment.finish();
          break;
        }
        case WorkKind::control:
          if (!(threadIdx.x % warpSize)) {
#ifdef JQ_KERNEL_TRACE
            useful =
#endif
                sm.dispatch.control(context, job.item, log);
#ifdef JQ_KERNEL_DEBUG
            if (debug.record) {
              auto &s = debug.record[blockIdx.x + 1];
              s.head = sm.dispatch.head;
              s.tail = sm.dispatch.tail;
              s.next = sm.dispatch.next;
              s.end = sm.dispatch.end;
              s.weights = sm.weight.available;
              s.activation = sm.activation.available;
              s.issued = sm.dispatch.issued;
              s.completed = sm.dispatch.completed;
              s.magic = 1;
            }
#endif
          }
          break;
        default:
          __trap();
        }
      }
#ifdef JQ_KERNEL_TRACE
      if (!(threadIdx.x % Threads)) {
        if (useful)
          trace->emit(unsigned(job.item.kind), job.item, Threads / warpSize);
        else
          trace->idle += clock64() - trace->cycle;
      }
#endif
    }
  }

  template <int Cap, class Log>
  __device__ __forceinline__ void stream(unsigned mask, unsigned spin, Log log) {
    l1::reconfigure<C::initialCap, Cap, C::switchBarrier, C::threads>();
    if constexpr (Cap > C::initialCap)
      run<threadsPerGroup>(mask, spin, log);
    else
      run<warpSize>(mask, spin, log);
    l1::reconfigure<Cap, C::initialCap, C::switchBarrier, C::threads>();
  }

  template <class Log>
  __device__ __forceinline__ void execute(bool mma, unsigned mask, unsigned spin, Log log) {
    auto &state = sm.dispatch.mode;
    while (true) {
      if constexpr (C::dual) {
        if (state.active) {
          if (mma)
            stream<C::highCap>(mask, spin, log);
          else
            stream<C::lowCap>(mask, spin, log);
        } else {
          if (mma)
            run<threadsPerGroup>(mask, spin, log);
          else
            run<warpSize>(mask, spin, log);
        }
      } else {
        if (mma)
          run<threadsPerGroup>(mask, spin, log);
        else
          run<warpSize>(mask, spin, log);
      }
      __syncthreads();
      bool change = state.requested();
      __syncthreads();
      if (!change)
        break;
      if (!threadIdx.x) {
        log.transition(sm.dispatch.current, state.desired);
        state.init(state.desired);
#ifdef JQ_KERNEL_TRACE
        trace->mark(14);
#endif
      }
      __syncthreads();
    }
  }
};
} // namespace jq::l2::ctrl
