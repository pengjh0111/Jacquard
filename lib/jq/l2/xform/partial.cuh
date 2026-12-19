#pragma once
#include "jq/common/trace.cuh"
#include "jq/l0/sync.cuh"
#include "jq/l1/counters.cuh"
#include "jq/l1/state_transfer.cuh"
#include "jq/l2/ctrl/plan_lines.cuh"

namespace jq::l2::xform {

// Each slot holds one complete warpgroup fragment in lane-major stripes.
// The elected group sums in part order, including its own register at that
// exact position. No sender polls the other contributors.
struct LastArrival {
  float *parts;
  l1::Counters counters;
  uint32_t event;
  int barrier;
  uint32_t *winner;

  template <int S, int F>
  __device__ __forceinline__ bool merge(unsigned part, unsigned count, float (&acc)[S][F]) const {
    int lane = threadIdx.x % threadsPerGroup;
    constexpr unsigned stride = S * F * threadsPerGroup;
#pragma unroll
    for (int s = 0; s < S; ++s)
#pragma unroll
      for (int f = 0; f < F; ++f)
        parts[part * stride + (s * F + f) * threadsPerGroup + lane] = acc[s][f];
    l0::named_bar_sync(barrier, threadsPerGroup);
    if (!lane)
      *winner = counters.arrive_last(event, 1, count);
    l0::named_bar_sync(barrier, threadsPerGroup);
    if (!*winner)
      return false;
#pragma unroll
    for (int s = 0; s < S; ++s)
#pragma unroll
      for (int f = 0; f < F; ++f) {
        float sum = 0;
        for (unsigned i = 0; i < count; ++i) {
          float v =
              i == part ? acc[s][f] : parts[i * stride + (s * F + f) * threadsPerGroup + lane];
          sum = __fadd_rn(sum, v);
        }
        acc[s][f] = sum;
      }
    return true;
  }
};

struct Partial {
  static constexpr reg::OpTraits kTraits{.name = "partial",
                                         .cls = "xform",
                                         .role = "compute",
                                         .header = "jq/l2/xform/partial.cuh",
                                         .cpp = "jq::l2::xform::Partial",
                                         .implements = "jq_warp.reduce.partial",
                                         .templ = ""};
  float *global, *shared;
  l1::Signals *signals;
  l1::Counters counters;
  int eventBase, stride, pushMax, worker;
#ifdef JQ_KERNEL_TRACE
  TraceWriter trace;
  int localCode, remoteCode, globalCode, config;
#endif
  using Scope = l1::Channel;
  __device__ __forceinline__ Scope channel(int from, int to, int bytes, ctrl::Division d,
                                           int plane) const {
    if (!shared || plane >= 2)
      return Scope::global;
    int g = d.line.groups, cs = d.line.cluster;
    if (from / g == to / g)
      return Scope::cta;
    if (from / (g * cs) != to / (g * cs) || bytes > pushMax)
      return Scope::global;
    // Only the final nonempty interval before the receiving CTA may push.
    return d.workers().split(from / d.line.pair + 1) ==
                   d.workers().split(to / g * (g / d.line.pair))
               ? Scope::cluster
               : Scope::global;
  }
  template <Scope C, bool Send, int S, int F>
  __device__ __forceinline__ void transfer(int from, int to, int plane, ctrl::Division d,
                                           float (&acc)[S][F]) const {
    int g = d.line.groups;
    bool prefix = plane >= 2;
    int i = prefix ? 2 * d.grid * g + plane - 2 : plane * d.grid * g + from;
    // Every sender has at most one trailing interval per line. The final
    // logical worker cannot send locally, leaving its slots for cluster pushes.
    int slot = plane * g + (C == Scope::cluster ? g - d.line.pair + to % d.line.pair : from % g);
    l1::Transfer t{C == Scope::global ? global + i * stride : shared + slot * stride,
                   C == Scope::global ? nullptr : signals + slot,
                   counters,
                   uint32_t(eventBase + i),
                   (Send ? to : from) / g % d.line.cluster,
                   worker % g + 1};
#ifdef JQ_KERNEL_TRACE
    auto record = trace;
    if constexpr (Send)
      record.start();
#endif
    using Move = l1::StateTransfer<C>;
    if constexpr (Send) {
      Move::send(t, acc);
#ifdef JQ_KERNEL_TRACE
      int code = C == Scope::cta ? localCode : C == Scope::cluster ? remoteCode : globalCode;
      if (threadIdx.x % threadsPerGroup == 0)
        record.emit(threadIdx.x / warpSize, code, 0, config, from, to);
#endif
    } else {
      Move::recv_add(t, acc);
    }
  }
  template <bool Send, int S, int F>
  __device__ __forceinline__ void exchange(int from, int to, int plane, ctrl::Division d,
                                           float (&acc)[S][F]) const {
    switch (channel(from, to, sizeof(acc) * threadsPerGroup, d, plane)) {
    case Scope::cta:
      transfer<Scope::cta, Send>(from, to, plane, d, acc);
      break;
    case Scope::cluster:
      transfer<Scope::cluster, Send>(from, to, plane, d, acc);
      break;
    case Scope::global:
      transfer<Scope::global, Send>(from, to, plane, d, acc);
      break;
    }
  }
  template <int S, int F>
  __device__ __forceinline__ bool merge(ctrl::Division d, int plane, l1::Command cmd,
                                        float (&acc)[S][F]) const {
    int pair = d.line.pair, partner = worker % pair, logical = worker / pair;
    auto map = d.workers();
    int head = d.line.prefix && (cmd.flags & l1::Head) ? cmd.expert : -1;
    if (d.line.prefix && (cmd.flags & l1::Prefix)) {
      exchange<true>(worker, cmd.target, 2 + cmd.expert * pair + partner, d, acc);
      return false;
    }
    if (head >= 0 && (cmd.flags & l1::Last))
      exchange<false>(map.prefixWorker(head) * pair + partner, worker, 2 + head * pair + partner, d,
                      acc);
    if (!(cmd.flags & l1::Last)) {
      int end = map.split(logical + 1) + d.line.pages - cmd.page - cmd.pages;
      int owner = map.owner(end) * pair + partner;
      exchange<true>(worker, owner, plane, d, acc);
      return false;
    }
    int firstPage = cmd.flags & l1::Head ? d.line.prefix : 0;
    if (cmd.page > firstPage) {
      int start = map.split(logical) - cmd.page + firstPage;
      int first = logical - 1;
      while (first > 0 && map.split(first) > start)
        --first;
      // The owner's own registers are first, then increasing K.
      for (int i = first; i < logical; ++i)
        if (map.split(i + 1) > map.split(i))
          exchange<false>(i * pair + partner, worker, plane, d, acc);
    }
    return true;
  }
};
} // namespace jq::l2::xform
