#pragma once
#include "jq/l2/ctrl/dispatch.cuh"
#include "jq/l2/mem/gather_rows.cuh"
#include "jq/l2/mem/pack_rows.cuh"
#include "jq/l2/mem/tma_page.cuh"
#include "jq/l2/mem/tma_rows.cuh"
#include "jq/l2/mma/fragment.cuh"
#include "jq/l2/xform/epi_swiglu_store.cuh"
#include "jq/l2/xform/epi_weighted_slot.cuh"
#include "jq/l2/xform/partial.cuh"

namespace jq::l2::ctrl {
// Partition compact token rows across the whole grid, including the
// controller. The row owner publishes only after its last vector store.
template <class T>
__device__ __forceinline__ void packSelected(const Bootstrap &boot, const T *x, T *out,
                                             const unsigned *pairs, unsigned stride, unsigned k,
                                             unsigned hidden, l1::Counters events, unsigned first) {
  auto n = boot.params.experts;
  for (unsigned row = blockIdx.x; row < boot.lines[n - 1].tokens; row += gridDim.x) {
    unsigned lo = 0, hi = n;
    while (lo < hi) {
      unsigned mid = (lo + hi) / 2;
      if (boot.lines[mid].tokens <= row)
        lo = mid + 1;
      else
        hi = mid;
    }
    unsigned e = lo;
    if (boot.params.byCount[boot.counts[e]].strategy != Strategy::packed)
      continue;
    unsigned begin = e ? boot.lines[e - 1].tokens : 0;
    CsrTokens rows{{int(e * stride + row - begin), pairs, int(k)}};
    mem::pack_rows(out + row * hidden, x, rows, 1, hidden, 0, 1);
    __syncthreads();
    if (!threadIdx.x)
      events.notify(first + e);
  }
}
template <class T> struct ExpertData {
  const T *x;
  T *h;
  const uint32_t *pairs;
  const float *weights;
  T *slots;
  float *partials;
  const CUtensorMap *up, *down, *hidden;
  route::CombineUnit<T> combine;
  unsigned hBase, cutBase;
  T *packed = nullptr;
  const CUtensorMap *packedMap = nullptr;
  unsigned packDone = 0;
  uint64_t *times = nullptr;
  T *sharedH = nullptr;
  T *sharedOut = nullptr;
  const CUtensorMap *sharedUp = nullptr, *sharedDown = nullptr, *sharedHidden = nullptr;
};

template <class Config> struct ExpertStorage {
  Dispatch<Config::capacity, Config::depth> dispatch;

  Selection mail[Config::threads / warpSize];
  unsigned winners[Config::threads / threadsPerGroup];
  unsigned long long firstPage, firstChain, lastFragment;
  alignas(1024)
      uint8_t pages[Config::capacity * Config::depth * (Config::weightBytes + Config::actBytes)];
  alignas(1024) uint8_t resident[Config::residentBytes];
  __device__ void init(DispatchContext context) {
    dispatch.pool.init();
    if (!threadIdx.x) {
      firstPage = firstChain = ~0ull;
      lastFragment = 0;
      dispatch.init(context);
    }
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
    return sm.dispatch.queues.select(mask, scan, [&](Item item) {
      if (item.kind != WorkKind::chain)
        return true;
      bool ready = !item.target || context.counters.ready(data.hBase + item.event, item.target);
      if (sm.dispatch.fragment(item).lease.variant.strategy == Strategy::packed)
        ready = context.counters.ready(data.packDone + item.expert,
                                       context.bootstrap.counts[item.expert]);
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
  template <int N, int S, class Log> __device__ __forceinline__ void chain(Selection job, Log log) {
    auto item = job.item;
    auto &fragment = sm.dispatch.fragment(item);
    auto &l = fragment.lease;
    if (!(threadIdx.x % threadsPerGroup))
      log.chain(fragment);
    unsigned group = threadIdx.x / threadsPerGroup, barrier = group + 1;
    using Shape = mma::Tile<T, N, S, C::pageK>;
    auto &pool = sm.dispatch.pool;
    auto w = sm.dispatch.windows[item.key % C::capacity];
    mma::Pipe<C::depth> pipe{
        w, pool.full, pool.empty, sm.pages, C::weightBytes + C::actBytes, item.page, item.pages};
    bool isShared = shared(l);
    auto weight = l.projection ? (isShared ? data.sharedDown : data.down)
                               : (isShared ? data.sharedUp : data.up);
    auto dense = l.projection ? (isShared ? data.sharedHidden : data.hidden) : data.packedMap;
    unsigned row = ((isShared ? 0u : unsigned(item.expert)) * l.rows + item.row) * rows * S;
    bool resident = l.variant.strategy == Strategy::resident;
    if (resident) {
      if (threadIdx.x % threadsPerGroup < warpSize) {
        unsigned claim = 0;
        if (!(threadIdx.x % warpSize))
          claim = atomicExch(&sm.dispatch.residentClaim, 1u);
        if (!__shfl_sync(fullWarpMask, claim, 0))
          for (unsigned page = 0; page < l.pages; ++page)
            mem::GatherRows<T, N, bk>::template issue<panels>(
                sm.resident + page * N * C::pageK * sizeof(T), data.x, C::hidden,
                CsrTokens{pairs(l)}, l.count, page, &sm.dispatch.residentFull);
      }
      l0::mbar_wait_parity(&sm.dispatch.residentFull, sm.dispatch.residentPhase);
    }
    auto supply = [&](uint8_t *dst, uint64_t *bar, unsigned page) {
      auto emit = [&]<mma::Input I, class List>(List list) {
        typename Shape::template Supply<I, List> src{
            weight,  data.x,   dense ? dense + l.count - 1 : nullptr, list, row, l.offset,
            l.count, C::hidden};
        src(dst, bar, page);
      };
      if (l.projection || l.variant.strategy == Strategy::packed)
        emit.template operator()<mma::Input::dense>(Dense{0});
      else if (resident)
        emit.template operator()<mma::Input::resident>(Dense{0});
      else if (isShared)
        emit.template operator()<mma::Input::gather>(Dense{int(l.offset)});
      else
        emit.template operator()<mma::Input::gather>(CsrTokens{pairs(l)});
    };
    if (data.times && !(threadIdx.x % threadsPerGroup))
      atomicMin(&sm.firstChain, l0::globaltimer_ns());
    if (threadIdx.x % threadsPerGroup < warpSize) {
      pipe.prime(supply, 0, 1);
      if (data.times && !(threadIdx.x % warpSize))
        atomicMin(&sm.firstPage, l0::globaltimer_ns());
    }
    typename Shape::Math math;
#ifdef JQ_KERNEL_TRACE
    trace->phase = l.projection;
    mma::PageWait wait{};
    pipe.template run<Shape, C::inflight, false, true>(math, supply, 1, 0,
                                                       resident ? sm.resident : nullptr, &wait);
    trace->pageWait += wait.total;
    trace->firstWait += wait.first;
#else
    pipe.template run<Shape, C::inflight, false>(math, supply, 1, 0,
                                                 resident ? sm.resident : nullptr);
#endif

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
        xform::EpiWeightedSlot<rows, S, N>::run(math.acc, Dense{int(l.offset)}, l.count, item.row,
                                                nullptr, data.sharedOut, C::hidden);

      } else {
        xform::EpiWeightedSlot<rows, S, N>::run(math.acc, pairs(l), l.count, item.row, data.weights,
                                                data.slots, C::hidden);
      }
    }
    l0::named_bar_sync(barrier, threadsPerGroup);
    if (threadIdx.x % threadsPerGroup == 0) {
      if (data.times)
        atomicMax(&sm.lastFragment, l0::globaltimer_ns());
      if (tail && l.projection) {
        item.kind = WorkKind::combine;
        sm.dispatch.enqueue(item);
      } else
        fragment.finish();
    }
  }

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
        C::visit(job.item.variant, [&]<int N, int S>() { chain<N, S>(job, log); });
      } else {
        switch (job.item.kind) {
        case WorkKind::combine: {
          auto &fragment = sm.dispatch.fragment(job.item);
          auto &l = fragment.lease;
          if (shared(l))
            data.combine.arrive(Dense{int(l.offset)}, l.count, job.item.row);
          else
            data.combine.arrive(CsrTokens{pairs(l)}, l.count, job.item.row);
          __syncwarp();
          if (!(threadIdx.x % warpSize)) {
            if (data.times)
              atomicMax(&sm.lastFragment, l0::globaltimer_ns());
            fragment.finish();
          }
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
              s.weights = sm.dispatch.pool.freeUnits;
              s.activation = 0;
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
