#pragma once
#include "jq/common/trace.cuh"
#include "jq/l1/state_transfer.cuh"
#include "jq/l2/ctrl/plan_lines.cuh"

namespace jq::l2::xform {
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
  __device__ __forceinline__ Scope channel(int from, int to, int bytes, ctrl::Division d, int plane,
                                           int head) const {
    if (!shared)
      return Scope::global;
    int g = d.line.groups, cs = d.line.cluster;
    if (from / g == to / g)
      return Scope::cta;
    if (from / (g * cs) != to / (g * cs) || bytes > pushMax)
      return Scope::global;
    if (plane >= 2)
      return Scope::cluster;
    // A seed takes priority. Otherwise choose the last nonempty remote
    // interval even when there are empty workers before the owner.
    if (head >= 0) {
      int source = d.workers().prefixWorker(head) * d.line.pair / g;
      if (source != to / g && source / cs == to / g / cs)
        return Scope::global;
    }
    return d.workers().split(from / d.line.pair + 1) ==
                   d.workers().split(to / g * (g / d.line.pair))
               ? Scope::cluster
               : Scope::global;
  }
  template <Scope C, bool Send, int S, int F>
  __device__ __forceinline__ void transfer(int from, int to, int plane, ctrl::Division d,
                                           float (&acc)[S][F], int &phase) const {
    int g = d.line.groups;
    bool prefix = plane >= 2;
    int i = prefix ? 2 * d.grid * g + plane - 2 : plane * d.grid * g + from;
    int signal = prefix ? 2 * g + plane - 2 : plane * g;
    l1::Transfer t{C == Scope::global ? global + i * stride : shared + (to % g) * stride,
                   C == Scope::global ? nullptr : signals + signal + (prefix ? 0 : from % g),
                   C == Scope::global ? nullptr : signals + signal + (prefix ? 0 : to % g),
                   counters,
                   uint32_t(eventBase + i),
                   (Send ? to : from) / g % d.line.cluster,
                   worker % g + 1,
                   from == to};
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
      Move::recv_add(t, acc, phase);
      Move::release(t);
      if constexpr (C != Scope::global)
        if (!prefix)
          phase ^= 1;
    }
  }
  template <bool Send, int S, int F>
  __device__ __forceinline__ void exchange(int from, int to, int plane, ctrl::Division d,
                                           float (&acc)[S][F], int &phase, int head = -1) const {
    switch (channel(from, to, sizeof(acc) * threadsPerGroup, d, plane, head)) {
    case Scope::cta:
      transfer<Scope::cta, Send>(from, to, plane, d, acc, phase);
      break;
    case Scope::cluster:
      transfer<Scope::cluster, Send>(from, to, plane, d, acc, phase);
      break;
    case Scope::global:
      transfer<Scope::global, Send>(from, to, plane, d, acc, phase);
      break;
    }
  }
  template <int S, int F>
  __device__ __forceinline__ bool merge(ctrl::Division d, int plane, l1::Command cmd,
                                        float (&acc)[S][F]) const {
    int phase = 0;
    int pair = d.line.pair, partner = worker % pair, logical = worker / pair;
    auto map = d.workers();
    int head = d.line.prefix && (cmd.flags & l1::Head) ? cmd.expert : -1;
    if (d.line.prefix && (cmd.flags & l1::Prefix)) {
      exchange<true>(worker, cmd.target, 2 + cmd.expert * pair + partner, d, acc, phase);
      return false;
    }
    if (head >= 0 && (cmd.flags & l1::Last))
      exchange<false>(map.prefixWorker(head) * pair + partner, worker, 2 + head * pair + partner, d,
                      acc, phase);
    if (!(cmd.flags & l1::Last)) {
      int end = map.split(logical + 1) + d.line.pages - cmd.page - cmd.pages;
      int owner = map.owner(end) * pair + partner;
      exchange<true>(worker, owner, plane, d, acc, phase, head);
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
          exchange<false>(i * pair + partner, worker, plane, d, acc, phase, head);
    }
    return true;
  }
};
} // namespace jq::l2::xform
