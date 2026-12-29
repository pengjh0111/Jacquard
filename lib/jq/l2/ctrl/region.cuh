#pragma once
#include "jq/l2/ctrl/expert.cuh"

namespace jq::l2::ctrl {
struct Trial {
  ExpertData<cutlass::bfloat16_t> data;
  const DispatchContext *context;
  Selection job;
#ifdef JQ_KERNEL_TRACE
  TraceWriter *writer;
#endif
};
struct TrialLog {
  __device__ void chain(const Fragment &) {}
  __device__ void publish(const Lease &, unsigned, unsigned) {}
  __device__ void start(const Lease &) {}
  __device__ void complete(unsigned, l1::Progress *) {}
};

// Instantiate a single production handler. These entries are assembled
// only. The final layer assembly also checks interactions among handlers.
template <int N, int S, bool Token, mma::Share Sharing> struct Region {
  using HiddenColumns = jq::ColumnMap<>;
  static constexpr int singleRowPhases = 0;
  static constexpr bool direct = false;
  using Element = cutlass::bfloat16_t;
  static constexpr int pageK = swizzleSpanBytes / sizeof(Element);
  using Shape = mma::Tile<Element, N, S, pageK, Token, Sharing>;
  static constexpr int threads = threadsPerGroup * Shape::groups;
  static constexpr int capacity = 2, depth = 2, reserve = depth, reserveAct = depth, inflight = 1,
                       slots = capacity * depth, actSlots = slots;
  static constexpr int topK = 2, hidden = 4 * pageK, intermediate = 2 * pageK,
                       hiddenPitch = intermediate, maxTokens = 2 * Shape::tokens,
                       maxWidth = Shape::tokens, maxParts = 2, sharedIntermediate = 0;
  static constexpr int residentBytes = maxWidth * hidden * sizeof(Element),
                       weightBytes = Shape::weightBytes, actBytes = Shape::actBytes;
  static constexpr int pairStride = maxTokens, bandWords = 0, logStride = 1;
  static constexpr int upRows = 2 * intermediate / 64, downRows = hidden / 64;
  static constexpr int downK = pageK, unitBytes = weightBytes + actBytes;
  template <class F> __device__ static void visit(unsigned, F call) {
    call.template operator()<N, S, Token, Sharing>();
  }
};

template <int N, int S, bool Token, int Cap, int Launch, WorkKind Kind, mma::Share Sharing>
__device__ __forceinline__ void trial(const Trial &p, unsigned char *mem) {
  using C = Region<N, S, Token, Sharing>;
  auto &sm = *reinterpret_cast<ExpertStorage<C> *>(mem);
  auto &context = *reinterpret_cast<DispatchContext *>(mem + sizeof(sm));
  if (!threadIdx.x)
    context = *p.context;
  l1::reconfigure<Launch, Cap, 1, C::threads>();
  Expert<C> executor{p.data, context, sm, C::capacity
#ifdef JQ_KERNEL_TRACE
                     ,
                     p.writer
#endif
  };
  if constexpr (Kind == WorkKind::chain)
    executor.template chain<N, S, Token, Sharing, C::pageK>(p.job, TrialLog{});
  else if (threadIdx.x % C::threads < warpSize) {
    if constexpr (Kind == WorkKind::control)
      executor.control(p.job.item, TrialLog{});
    if constexpr (Kind == WorkKind::combine)
      executor.combine(p.job.item);
    if constexpr (Kind == WorkKind::feed)
      executor.feed(p.job.item);
  }
  l1::reconfigure<Cap, Launch, 1, C::threads>();
}
} // namespace jq::l2::ctrl
