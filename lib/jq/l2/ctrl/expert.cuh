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
#include "jq/l2/xform/token_m.cuh"

namespace jq::l2::ctrl {
// Partition compact token rows across the whole grid, including the
// controller. The row owner publishes only after its last vector store.
template <class T>
__device__ __forceinline__ void packSelected(const Bootstrap &boot, const T *x, T *out,
                                             const unsigned *pairs, unsigned stride, unsigned k,
                                             unsigned hidden, l1::Counters events, unsigned first,
                                             uint64_t *ready = nullptr) {
  auto n = boot.params.experts;
  unsigned total = boot.tokens();
  unsigned chunk = Bootstrap::ceilDiv(total, gridDim.x);
  unsigned stop = min(total, (blockIdx.x + 1) * chunk);
  for (unsigned row = blockIdx.x * chunk; row < stop;) {
    unsigned lo = 0, hi = n;
    while (lo < hi) {
      unsigned mid = (lo + hi) / 2;
      if (boot.prefix[mid + 1].tokens <= row)
        lo = mid + 1;
      else
        hi = mid;
    }
    unsigned e = lo;
    unsigned firstRow = row;
    row = min(stop, boot.prefix[e + 1].tokens);
    if (boot.params.byCount[boot.counts[e]].strategy != Strategy::packed)
      continue;
    unsigned begin = boot.offset(e);
    CsrTokens rows{{int(e * stride + firstRow - begin), pairs, int(k)}};
#ifdef JQ_DIAG_INPUT
    if (!threadIdx.x) {
      timing::mark(129, e);
      timing::mark(130, firstRow);
      for (unsigned r = 0; r < row - firstRow; ++r)
        timing::mark(131, rows.pairs.row(r));
    }
#endif
    mem::pack_rows(out + firstRow * hidden, x, rows, row - firstRow, hidden, 0, 1);
    __syncthreads();
    if (!threadIdx.x) {
      if (ready)
        atomicMax(reinterpret_cast<unsigned long long *>(ready + e), l0::globaltimer_ns());
      events.notify(first + e, row - firstRow);
#ifdef JQ_KERNEL_TIMING
      timing::cta(60, e);
#endif
    }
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
  const CUtensorMap *packedMap = nullptr;
  uint64_t *times = nullptr;
  T *sharedH = nullptr;
  T *sharedOut = nullptr;
  const CUtensorMap *sharedUp = nullptr, *sharedDown = nullptr, *sharedHidden = nullptr;
};

template <unsigned Bytes> struct ResidentBuffer {
  alignas(1024) uint8_t data[Bytes];
  __device__ uint8_t *get() { return data; }
};
template <> struct ResidentBuffer<0> {
  __device__ uint8_t *get() { return nullptr; }
};

template <class Config> struct ExpertStorage {
  static constexpr unsigned bytes =
      Config::capacity * Config::depth * (Config::weightBytes + Config::actBytes);
  Dispatch<Config::capacity, Config::depth, bytes / Config::unitBytes, Config::unitBytes,
           Config::pageK, Config::downK, Config::direct, Config::bandWords>
      dispatch;

  Selection mail[Config::threads / warpSize];
  unsigned winners[Config::threads / threadsPerGroup];
  unsigned long long firstPage, firstChain, lastFragment;
  alignas(1024) uint8_t pages[bytes];
  [[no_unique_address]] ResidentBuffer<Config::residentBytes> resident;
  __device__ void init(const DispatchContext &context) {
    dispatch.pool
        .template init<Config::fullArrivals, Config::emptyArrivals, Config::initialPhase>();
    if (!threadIdx.x) {
      firstPage = firstChain = ~0ull;
      lastFragment = 0;
      dispatch.reset(context);
    }
  }
};

struct FeedBinding {
  static constexpr reg::OpTraits kTraits{.name = "feed",
                                         .cls = "ctrl",
                                         .header = "jq/l2/ctrl/expert.cuh",
                                         .cpp = "jq::l2::ctrl::Expert",
                                         .implements = "warp.feed",
                                         .templ = "Config",
                                         .handoff = "page_full",
                                         .participantWarps = 1};
};
struct ExpertBinding {
  static constexpr reg::OpTraits kTraits{.name = "worker",
                                         .cls = "ctrl",
                                         .header = "jq/l2/ctrl/expert.cuh",
                                         .cpp = "jq::l2::ctrl::Expert",
                                         .implements = "warp.worker",
                                         .templ = "Config",
                                         .handoff = "issue",
                                         .participantWarps = 1};
};
template <class C> struct Expert {
  using T = typename C::Element;
  const ExpertData<T> &data;
  const DispatchContext &context;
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
  unsigned borrow = 0;
  static constexpr int rows = 64, bk = swizzleSpanBytes / sizeof(T), panels = C::pageK / bk;
  static_assert(C::pageK % bk == 0 && C::downK % bk == 0);
  template <class F> __device__ __forceinline__ static void project(unsigned p, F action) {
    if constexpr (C::downK != C::pageK) {
      if (p) {
        action.template operator()<C::downK>();
        return;
      }
    }
    action.template operator()<C::pageK>();
  }
  static_assert(C::reserve >= C::inflight + 1 && C::reserveAct >= C::inflight + 1);
  static_assert(C::slots > C::reserve && C::actSlots > C::reserveAct);
  static_assert(C::capacity == 1 ||
                (C::slots >= C::capacity * C::depth && C::actSlots >= C::capacity * C::depth));

  __device__ __forceinline__ Selection select(unsigned mask) {
    return sm.dispatch.queues.select(mask, scan, [&](Item item) {
      // A supplier may wait for empty only after its consumer has an executor.
      return item.kind != WorkKind::feed ||
             Fragment::Ref(sm.dispatch.fragment(item).started).load(cuda::memory_order_acquire);
    });
  }

  __device__ bool shared(const Lease &l) const {
    return C::sharedIntermediate && l.expert == context.bootstrap.params.experts;
  }
  __device__ CsrPairs pairs(const Lease &l) {
    return {int(l.expert * C::pairStride + l.block * l.variant.width), data.pairs, C::topK};
  }
  template <int N, int S, bool Token, mma::Share Sharing, int K>
  __device__ __forceinline__ void supplyPage(Item item, const Lease &l, uint8_t *dst, uint64_t *bar,
                                             unsigned page) {
    using Shape = mma::Tile<T, N, S, K, Token, Sharing>;
    bool isShared = shared(l);
    auto weight = l.projection ? (isShared ? data.sharedDown : data.down)
                               : (isShared ? data.sharedUp : data.up);
    auto dense = l.projection ? (isShared ? data.sharedHidden : data.hidden) : data.packedMap;
    unsigned row = ((isShared ? 0u : unsigned(item.expert)) * l.rows + item.row) * Shape::rows;

    auto emit = [&]<mma::Input I, class List>(List list) {
      typename Shape::template Supply<I, List, typename C::HiddenColumns> src{
          weight,  data.x,    dense ? dense + l.count - 1 : nullptr, list, row, l.offset,
          l.count, C::hidden, {bool(l.projection && !isShared)}};
#ifdef JQ_DIAG_INPUT
      if (!(threadIdx.x % warpSize)) {
        timing::mark(124, item.key);
        timing::mark(125, unsigned(I));
        timing::mark(126, page);
        if (page == item.page) {
          if constexpr (I == mma::Input::dense)
            timing::mark(127, src.offset);
          else if constexpr (I == mma::Input::gather)
            for (unsigned r = 0; r < src.len; ++r)
              timing::mark(128, src.list.row(r));
        }
      }
#endif
      src(dst, bar, page);
    };
    if (l.projection || l.variant.strategy == Strategy::packed)
      emit.template operator()<mma::Input::dense>(Dense{0});
    else if (l.variant.strategy == Strategy::resident) {
      if constexpr (C::residentBytes)
        emit.template operator()<mma::Input::resident>(Dense{0});
      else
        __trap();
    } else if (isShared)
      emit.template operator()<mma::Input::gather>(Dense{int(l.offset)});
    else
      emit.template operator()<mma::Input::gather>(CsrTokens{pairs(l)});
  }

  __device__ __forceinline__ void prime(unsigned index, unsigned depth) {
    if (!depth)
      return;
#ifdef JQ_KERNEL_TIMING
    timing::mark(61, index);
#endif
    auto &d = sm.dispatch;
    auto item = d.describe(index);
    auto &f = d.fragment(item);
    auto &pool = d.pool;
    mma::Pipe<C::depth> pipe{d.windows[index % C::capacity],
                             pool.full,
                             pool.empty,
                             sm.pages,
                             C::unitBytes,
                             item.page,
                             item.pages};
    C::visit(item.variant,
             [&]<int N, int S, bool Token = false, mma::Share Sharing = mma::Share::none>() {
               project(f.lease.projection, [&]<int K>() {
                 pipe.prime(
                     [&](uint8_t *dst, uint64_t *bar, unsigned page) {
                       supplyPage<N, S, Token, Sharing, K>(item, f.lease, dst, bar, page);
                     },
                     0, depth);
               });
             });
    __syncwarp();
    if (!(threadIdx.x % warpSize)) {
      f.preissued = min(depth, unsigned(item.pages));
#ifdef JQ_KERNEL_TIMING
      timing::mark(83, f.lease.expert);
#endif
#ifdef JQ_KERNEL_TIMING
      timing::mark(62, index);
#endif

      if (data.times)
        atomicMin(&sm.firstPage, l0::globaltimer_ns());
    }
  }

  // Only descriptor allocation is serialized. Each participating warp
  // issues its own TMA and gather operations outside the critical section.
  template <class Log> __device__ void direct(unsigned count, Log log) {
    auto &d = sm.dispatch;
    for (unsigned i = threadIdx.x / warpSize; i < count; i += blockDim.x / warpSize) {
      unsigned index = UINT_MAX;
      if (!(threadIdx.x % warpSize)) {
        Fragment::Ref lock(d.openingLock);
        while (lock.exchange(1, cuda::memory_order_acquire)) {
        }
#ifdef JQ_KERNEL_TIMING
        timing::mark(63, d.tail);
#endif
        if (d.expand(context, log, true))
          index = d.tail - 1;
#ifdef JQ_KERNEL_TIMING
        timing::mark(64, index);
#endif
        lock.store(0, cuda::memory_order_release);
      }
      index = __shfl_sync(fullWarpMask, index, 0);
      if (index != UINT_MAX)
        prime(index, context.preissue);
    }
    __syncthreads();
  }
  template <class Log> __device__ void begin(Log log) {
    sm.init(context);
    __syncthreads();
    if constexpr (C::sharedIntermediate) {
      if (context.owner < context.bootstrap.sharedCount(context.bootstrap.params, 0))
        direct(1, log);
    }
  }
  template <class Log> __device__ void launch(Log log) {
    auto &d = sm.dispatch;
    for (unsigned p = threadIdx.x; p < 2; p += blockDim.x)
      d.attach(context, p);
    __syncthreads();
    unsigned count = context.successors - min(context.successors, d.tail);
    __syncthreads();
    direct(count, log);
    for (unsigned i = threadIdx.x; i < d.tail; i += blockDim.x)
      d.publish(context, i);
    if (!threadIdx.x)
      d.activate(context);
    __syncthreads();
  }

  template <class Log> __device__ bool control(Item item, Log log) {
    auto &d = sm.dispatch;
    bool progress = false;
    unsigned index = UINT_MAX;
    if (!(threadIdx.x % warpSize)) {
#ifdef JQ_KERNEL_TIMING
      timing::mark(65, d.tail);
#endif
      auto before = d.head;
      d.retire(context, log);
#ifdef JQ_KERNEL_TIMING
      timing::mark(67, d.head);
#endif

      if (d.expand(context, log))
        index = d.tail - 1;
      progress = index != UINT_MAX || before != d.head;
    }
    index = __shfl_sync(fullWarpMask, index, 0);
    if (index != UINT_MAX) {
      if (d.tail - d.head <= context.successors)
        prime(index, context.preissue);
      __syncwarp();
      if (!(threadIdx.x % warpSize))
        d.publish(context, index);
    }
    if (!(threadIdx.x % warpSize)) {
#ifdef JQ_KERNEL_DEBUG
      // Snapshot before handing the cursors to the next control executor.
      if (debug.record && (progress || d.stopped() || !d.issued)) {
        auto &s = debug.record[blockIdx.x + 1];
        static_assert(C::capacity <= DebugRecord::capacity);
        s.head = d.head;
        s.tail = d.tail;
        s.next = d.cursor;
        s.end = d.current.end;
        s.freeUnits = d.pool.freeUnits;
        s.issued = d.issued;
        s.completed = d.completed;
        for (unsigned i = 0; i < 4; ++i) {
          auto &r = d.local.ranges[i];
          s.ranges[i][0] = r.first;
          s.ranges[i][1] = r.end;
          s.ranges[i][2] = r.stride;
          s.ranges[i][3] = r.taken;
        }
        s.incoming = d.local.count;
        for (unsigned i = 0; i < d.local.count; ++i)
          s.keys[i] = d.local.keys[i];
        for (unsigned i = 0; i < d.tail - d.head; ++i) {
          auto index = (d.head + i) % C::capacity;
          auto &f = d.frames[index];
          s.frames[i][0] = f.lease.id;
          s.frames[i][1] = f.unit;
          s.frames[i][2] = f.page;
          s.frames[i][3] = f.pages;
          s.frames[i][4] = d.windows[index].base;
        }
        s.magic = 1;
      }
#endif
#ifdef JQ_KERNEL_TIMING
      timing::mark(66);
#endif
      d.enqueue(item);
    }
    return progress;
  }
  __device__ __forceinline__ void feed(Item item) {
    auto &d = sm.dispatch;
    auto &f = d.fragment(item);
    auto &pool = d.pool;
    mma::Pipe<C::depth> pipe{d.windows[item.key % C::capacity],
                             pool.full,
                             pool.empty,
                             sm.pages,
                             C::unitBytes,
                             item.page,
                             item.pages};
#ifdef JQ_KERNEL_TIMING
    timing::mark(91, item.key);
#endif
    auto start = f.preissued;
    if (!start && data.times) {
      prime(item.key, 1);
      start = 1;
    }
#ifdef JQ_KERNEL_TRACE
    trace->phase = f.lease.projection;
    trace->firstWait = l0::globaltimer_ns() - f.published;
#endif
    C::visit(item.variant,
             [&]<int N, int S, bool Token = false, mma::Share Sharing = mma::Share::none>() {
               project(f.lease.projection, [&]<int K>() {
                 pipe.feed(
                     [&](uint8_t *dst, uint64_t *bar, unsigned page) {
                       supplyPage<N, S, Token, Sharing, K>(item, f.lease, dst, bar, page);
                     },
                     start);
               });
             });
    __syncwarp();
#ifdef JQ_KERNEL_TIMING
    timing::mark(92, item.key);
#endif
    if (!(threadIdx.x % warpSize))
      Fragment::Ref(f.started).store(2, cuda::memory_order_release);
  }
  template <int N, int S, bool Token, mma::Share Sharing, int K, class Log>
  __device__ __forceinline__ void chain(Selection job, Log log) {
    auto item = job.item;
    auto &fragment = sm.dispatch.fragment(item);
    auto &l = fragment.lease;

    using Shape = mma::Tile<T, N, S, K, Token, Sharing>;
    constexpr unsigned participants = Shape::groups * threadsPerGroup;
    unsigned group = threadIdx.x / participants, barrier = group + 1;
    unsigned half = (threadIdx.x % participants) / threadsPerGroup;
    if (!(threadIdx.x % participants))
      log.chain(fragment);
    auto &pool = sm.dispatch.pool;
    auto w = sm.dispatch.windows[item.key % C::capacity];
    mma::Pipe<C::depth> pipe{w,         pool.full, pool.empty, sm.pages, C::unitBytes,
                             item.page, item.pages};
    bool isShared = shared(l);
    bool resident = C::residentBytes && !Token && Shape::groups == 1 &&
                    l.variant.strategy == Strategy::resident;
    if (resident) {
      if (threadIdx.x % participants < warpSize) {
        unsigned claim = 0;
        if (!(threadIdx.x % warpSize))
          claim = atomicExch(&sm.dispatch.residentClaim, 1u);
        if (!__shfl_sync(fullWarpMask, claim, 0)) {
#ifdef JQ_DIAG_INPUT
          if (!(threadIdx.x % warpSize)) {
            timing::mark(132, item.key);
            for (unsigned row = 0; row < l.count; ++row)
              timing::mark(133, pairs(l).row(row));
          }
#endif
          for (unsigned page = 0; page < l.pages; ++page)
            mem::GatherRows<T, N, bk>::template issue<panels>(
                sm.resident.get() + page * N * C::pageK * sizeof(T), data.x, C::hidden,
                CsrTokens{pairs(l)}, l.count, page, &sm.dispatch.residentFull);
        }
      }
      l0::mbar_wait_parity(&sm.dispatch.residentFull, sm.dispatch.residentPhase);
    }
    auto supply = [&](uint8_t *dst, uint64_t *bar, unsigned page) {
      supplyPage<N, S, Token, Sharing, K>(item, l, dst, bar, page);
    };
    if (data.times && !(threadIdx.x % participants))
      atomicMin(&sm.firstChain, l0::globaltimer_ns());
    bool delegated = Shape::groups == 1 && context.feed && context.feed[item.variant];
    if (!delegated && !fragment.preissued && data.times && threadIdx.x % participants < warpSize) {
      pipe.prime(supply, 0, 1);
      if (!(threadIdx.x % warpSize))
        atomicMin(&sm.firstPage, l0::globaltimer_ns());
    }
    unsigned issued = delegated ? 0 : max(fragment.preissued, unsigned(data.times != nullptr));
    if (delegated && !(threadIdx.x % participants)) {
      Fragment::Ref(fragment.started).store(1, cuda::memory_order_release);
    }
    typename Shape::Math math;
#ifdef JQ_KERNEL_TRACE
    trace->phase = l.projection;
    trace->delegated = delegated;
    mma::PageWait wait{};
#endif
#ifdef JQ_KERNEL_TIMING
    mma::PageWait sample{};
#endif
    auto runPages = [&]<bool Delegate, bool Dot>() {
#ifdef JQ_KERNEL_TRACE
      pipe.template run<Shape, C::inflight, Delegate, true, Dot>(
          math, supply, issued, half, resident ? sm.resident.get() : nullptr, &wait);
#else
      pipe.template run<Shape, C::inflight, Delegate, false, Dot>(
          math, supply, issued, half, resident ? sm.resident.get() : nullptr
#ifdef JQ_KERNEL_TIMING
          ,
          &sample
#endif
      );
#endif
    };
    auto invoke = [&]<bool Delegate>() {
      if constexpr (C::singleRowPhases && !Token && N == 8 && S == 1 &&
                    Sharing == mma::Share::none) {
        if (l.count == 1 && !isShared && (C::singleRowPhases & (1u << l.projection))) {
#ifdef JQ_KERNEL_TIMING
          if (!(threadIdx.x % participants))
            timing::mark(118, item.key);
#endif
          runPages.template operator()<Delegate, true>();
          return;
        }
      }
      runPages.template operator()<Delegate, false>();
    };
    if (delegated)
      invoke.template operator()<true>();
    else
      invoke.template operator()<false>();
#ifdef JQ_KERNEL_TRACE
    trace->pageWait += wait.total;
    trace->firstWait += wait.first;
#endif
#ifdef JQ_KERNEL_TIMING
    if (!(threadIdx.x % participants)) {
      // One leader writes a contiguous identity packet after drain. Metadata
      // timestamps carry no meaning for the instruction that consumed it.
      timing::mark(100, item.key);
      timing::mark(101, fragment.unit);
      timing::mark(102, l.owner);
      timing::mark(103, item.page);
      timing::mark(104, fragment.part.index);
      timing::mark(105, fragment.part.target);
      timing::mark(106, item.block);
      timing::mark(107, item.variant);
      timing::mark(108, unsigned(l.variant.strategy));
      timing::mark(109, item.event);
      timing::mark(110, item.row);
      timing::mark(111, delegated);
      timing::mark(112, l.count);
      timing::mark(113, l.offset);
      timing::mark(114, l.variant.width);
      timing::mark(115, l.variant.tokenRows);
      timing::mark(116, l.variant.states);
      timing::mark(74, item.key, sample.full);
      timing::mark(75, item.key, sample.firstMma);
      timing::mark(76, item.key, sample.lastMma);
      timing::mark(77, l.id);
      timing::mark(78, (l.projection << 31) | (unsigned(l.owner != blockIdx.x) << 30) |
                           (l.expert << 16) | item.pages);
    }
#endif
    bool tail = true;
    if (fragment.part.target > 1) {
      // Consecutive blocks have disjoint spans, including the final short block.
      unsigned row = (l.projection ? C::upRows : 0) + item.row * (Shape::rows / rows);
      auto tile = uint64_t(l.offset) * (C::upRows + C::downRows);
      auto ptr = data.partials + (tile + row * l.count) * rows * C::maxParts;
      unsigned event = data.cutBase + l.offset * (C::upRows + C::downRows) + row;
#ifdef JQ_KERNEL_TIMING
      timing::mark(68, item.key);
#endif
      xform::LastArrival merge{ptr, context.counters, event, int(barrier), sm.winners + group};
      tail = merge.merge<Shape::groups, Token, Sharing == mma::Share::weight>(
          fragment.part.index, fragment.part.target, math.acc, l.count);
#ifdef JQ_KERNEL_TIMING
      timing::mark(69, item.key);
#endif
    }
    if (tail) {
      unsigned skip = Sharing == mma::Share::weight ? half * N : 0;
      unsigned localRow = Sharing == mma::Share::activation ? 2 * item.row + half : item.row;
      unsigned len = min(unsigned(Shape::width), l.count - min(skip, l.count));
      if (!l.projection) {
        typename C::HiddenColumns columns{!shared(l)};
        int ld = C::hiddenPitch;
        if constexpr (C::sharedIntermediate)
          if (shared(l))
            ld = C::sharedIntermediate;
        if constexpr (Token)
          xform::TokenM<T, N>::finish(math.acc[0], data.h, ld, Dense{int(l.offset)}, l.count,
                                      item.row, columns);
        else
          xform::EpiSwiGLUStore<T, rows, N>::finish(math.acc, shared(l) ? data.sharedH : data.h, ld,
                                                    Dense{int(l.offset + skip)}, len, localRow,
                                                    columns);
        // Publish ordinary stores to the async proxy before the h event.
        asm volatile("fence.proxy.async.global;" ::: "memory");
        l0::named_bar_sync(barrier, participants);
        if (threadIdx.x % participants == 0) {
#ifdef JQ_KERNEL_TIMING
          timing::mark(70, item.key);
#endif
          bool sliced = C::bandWords && !shared(l);
          log.publish(l, item.event, item.row);
          HiddenReady{context.counters, data.hBase}.publish(item.event, item.row, l.rows,
                                                            C::bandWords, sliced);
#ifdef JQ_KERNEL_TIMING
          timing::mark(71, item.key);
#endif
        }
      } else if constexpr (Token) {
        xform::TokenM<T, N>::store(math.acc[0], data.slots, C::hidden, pairs(l), l.count, item.row,
                                   data.weights);
      } else if (shared(l)) {
        xform::EpiWeightedSlot<rows, S, N>::run(math.acc, Dense{int(l.offset)}, l.count, item.row,
                                                nullptr, data.sharedOut, C::hidden);

      } else {
        auto outputPairs = pairs(l);
        outputPairs.slot0 += skip;
        xform::EpiWeightedSlot<rows, S, N>::run(math.acc, outputPairs, len, localRow, data.weights,
                                                data.slots, C::hidden);
      }
    }
    l0::named_bar_sync(barrier, participants);
    if (threadIdx.x % participants == 0) {
      if (data.times)
        atomicMax(&sm.lastFragment, l0::globaltimer_ns());
#ifdef JQ_KERNEL_TIMING
      timing::mark(73, item.key);
#endif
      if (tail && l.projection) {
        // Capture the entire row view in the queue entry before freeing
        // the frame. Token lists and BF16 slots live until grid departure.
        item.kind = WorkKind::combine;
        item.event = shared(l) ? l.offset : unsigned(pairs(l).slot0);
        item.target = l.count | (max(1u, l.variant.tokenRows / rows) << 16);
#ifdef JQ_KERNEL_TIMING
        timing::mark(72, item.key);
#endif
        sm.dispatch.enqueue(item);
#ifndef JQ_DIAG_JOINED
        fragment.finish();
#endif
      } else {
#ifdef JQ_KERNEL_TIMING
        timing::mark(79, item.key);
#endif
        sm.dispatch.finish(item.key);
      }
    }
  }

  __device__ __forceinline__ void combine(Item item) {
    unsigned count = item.target & 0xffff;
    unsigned panels = item.target >> 16;
#ifdef JQ_KERNEL_TIMING
    timing::mark(80, item.key);
    timing::mark(81, count);
    unsigned sums = 0;
#endif
#ifdef JQ_DIAG_WIDE_ACK
    auto acknowledge = [&](auto rows) {
      return data.combine.arriveWide(rows, count, item.row * panels, panels);
    };
#ifdef JQ_KERNEL_TIMING
    sums =
#endif
        C::sharedIntermediate && item.expert == context.bootstrap.params.experts
            ? acknowledge(Dense{int(item.event)})
            : acknowledge(CsrTokens{{int(item.event), data.pairs, C::topK}});
#else
    if (C::sharedIntermediate && item.expert == context.bootstrap.params.experts) {
#ifdef JQ_KERNEL_TIMING
      sums +=
#endif
          data.combine.arrive(Dense{int(item.event)}, count, item.row);
    } else {
      for (unsigned i = 0; i < panels; ++i) {
#ifdef JQ_KERNEL_TIMING
        sums +=
#endif
            data.combine.arrive(CsrTokens{{int(item.event), data.pairs, C::topK}}, count,
                                item.row * panels + i);
      }
    }
#endif
#ifdef JQ_KERNEL_TIMING
    timing::mark(82, sums);
#ifdef JQ_DIAG_RELEASE
    timing::mark(135, panels);
    timing::mark(136, item.row);
#endif
#endif
    __syncwarp();
    if (!(threadIdx.x % warpSize)) {
      if (data.times)
        atomicMax(&sm.lastFragment, l0::globaltimer_ns());
#ifdef JQ_KERNEL_TIMING
      timing::mark(79, item.key);
#endif
#ifdef JQ_DIAG_JOINED
      // The diagnostic keeps the frame until its independent sum returns.
      sm.dispatch.finish(item.key);
#else
      sm.dispatch.finishSum(item.key);
#endif
    }
  }

  // The mode supplies executor shape. Both forms acquire work through
  // select(). One election covers the whole decision including shutdown.
  template <int Threads, class Log>
  __device__ __forceinline__ void run(unsigned mask, unsigned spin, Log log) {
    unsigned barrier = threadIdx.x / max(unsigned(Threads), unsigned(threadsPerGroup)) + 1;
    auto &mail = sm.mail[(threadIdx.x / Threads) * (Threads / warpSize)];

    auto choose = [&]() {
      if (sm.dispatch.mode.requested() || sm.dispatch.stopped()) {
        Selection stop{};
        stop.stop = true;
        return stop;
      }
      constexpr auto chainMask = capability(WorkKind::chain);
      return select(Threads >= threadsPerGroup ? mask : mask & ~chainMask);
    };
#ifdef JQ_KERNEL_DEBUG
    auto begin = l0::globaltimer_ns();
#endif
    while (true) {
#ifdef JQ_KERNEL_DEBUG
      auto now = l0::globaltimer_ns();
      if (now - begin > debug.timeoutNs && !(threadIdx.x % Threads)) {
        auto count = l0::ld_acquire_gpu(context.counters.base + context.globalDone);
        debug.fail(FailureKind::event, context.globalDone, context.bootstrap.total(), count, now);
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
      // A collective claim opens exactly one round. A chain owns the
      // whole group. Otherwise each spare warp can take one bounded job.
      // Never lend a second warp to a feed waiting on a consumer.
      bool collective = job.item.kind == WorkKind::chain;
#ifdef JQ_DIAG_LOAN_EVENTS
      bool offered = false;
#endif
#ifdef JQ_KERNEL_TRACE
      unsigned permission = mask;
      bool lent = false;
#endif
      if constexpr (Threads > warpSize) {
        if (!collective && !job.owns(threadIdx.x / warpSize)) {
          auto eligible = job.loanMask(borrow);
#ifdef JQ_DIAG_LOAN_EVENTS
          offered = true;
          timing::mark(120, (unsigned(job.item.kind) << 16) | eligible);
#endif
#ifdef JQ_KERNEL_TRACE
          permission = eligible;
          lent = true;
#endif
          job = eligible ? broadcast<warpSize>(sm.mail[threadIdx.x / warpSize], barrier,
                                               [&] { return select(eligible); })
                         : Selection{};
#ifdef JQ_DIAG_LOAN_EVENTS
          timing::mark(121, job.found ? unsigned(job.item.kind) : 0);
#endif
        }
      }
      if (job.found) {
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
        if (job.item.kind == WorkKind::combine && !(threadIdx.x % warpSize)) {
          auto claim = job.item;
          claim.variant = permission;
          trace->emit(18, claim, lent ? 1 : Threads / warpSize);
        }
#endif
#ifdef JQ_KERNEL_TIMING
        if (!(threadIdx.x % (collective ? Threads : warpSize)))
          timing::mark(90 + unsigned(job.item.kind), job.item.key);
#endif
        if (job.item.kind == WorkKind::chain) {
          if constexpr (Threads >= threadsPerGroup)
            C::visit(job.item.variant,
                     [&]<int N, int S, bool Token = false, mma::Share Sharing = mma::Share::none>()
                         __attribute__((always_inline)) {
                           if constexpr ((Threads == 2 * threadsPerGroup) ==
                                         (Sharing != mma::Share::none))
                             project(sm.dispatch.fragment(job.item).lease.projection,
                                     [&]<int K>() { chain<N, S, Token, Sharing, K>(job, log); });
                           else
                             __trap();
                         });
          else
            __trap();
        } else {
          switch (job.item.kind) {
          case WorkKind::feed:
            feed(job.item);
            break;
          case WorkKind::combine: {
            combine(job.item);
            break;
          }
          case WorkKind::control:
#ifdef JQ_KERNEL_TRACE
            useful =
#endif
                control(job.item, log);
            break;
          default:
            __trap();
          }
        }
#ifdef JQ_KERNEL_TRACE
        if (!(threadIdx.x % (collective ? Threads : warpSize))) {
          if (useful)
            trace->emit(unsigned(job.item.kind), job.item, collective ? Threads / warpSize : 1);
          else
            trace->idle += clock64() - trace->cycle;
        }
#endif
      }
#ifdef JQ_DIAG_LOAN_EVENTS
      if (offered && job.found)
        timing::mark(122, job.item.key);
#endif
      // Close even failed claims before the next election. No warp
      // holds a queue lock across this reuse of the group barrier.
      if constexpr (Threads > warpSize)
        if (!collective)
          l0::named_bar_sync(barrier, Threads);
#ifdef JQ_DIAG_LOAN_EVENTS
      if (offered)
        timing::mark(123, job.found ? unsigned(job.item.kind) : 0);
#endif
#ifdef JQ_KERNEL_TIMING
      if (job.found && !collective && job.item.kind != WorkKind::control)
        timing::mark(117, job.item.key);
#endif
#ifdef JQ_KERNEL_TRACE
      if (job.found && job.item.kind == WorkKind::combine && !(threadIdx.x % warpSize)) {
        trace->start();
        trace->emit(19, job.item, Threads / warpSize);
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
  __device__ __forceinline__ void execute(unsigned streamCap, unsigned groupMask, unsigned warpMask,
                                          unsigned spin, Log log) {
    auto &state = sm.dispatch.mode;
    while (true) {
      if constexpr (C::dual) {
        if (state.active) {
          if (streamCap == C::highCap)
            stream<C::highCap>(groupMask, spin, log);
          else
            stream<C::lowCap>(warpMask, spin, log);
        } else {
          run<threadsPerGroup>(groupMask, spin, log);
        }
      } else if constexpr (C::paired) {
        static_assert(C::threads == 2 * threadsPerGroup);
        if (state.active)
          run<2 * threadsPerGroup>(groupMask, spin, log);
        else
          run<threadsPerGroup>(groupMask, spin, log);
      } else {
        run<threadsPerGroup>(groupMask, spin, log);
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
