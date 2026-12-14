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
  __device__ __forceinline__ static Scope channel(int from, int to, int groups, int cluster,
                                                  int bytes, int limit) {
    if (from / groups == to / groups)
      return Scope::cta;
    // Only the last WG in the preceding CTA can use the remote slot.
    if (from / (groups * cluster) == to / (groups * cluster) && from + 1 == to / groups * groups &&
        bytes <= limit)
      return Scope::cluster;
    return Scope::global;
  }
  template <Scope C, bool Send, int S, int F>
  __device__ __forceinline__ void transfer(int from, int to, int plane, ctrl::Division d,
                                           float (&acc)[S][F], int &phase) const {
    int g = d.line.groups;
    int i = plane * d.grid * g + from;
    l1::Transfer t{C == Scope::global ? global + i * stride : shared + (to % g) * stride,
                   signals + plane * g + from % g,
                   signals + plane * g + to % g,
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
      Move::recv_add(t, acc, phase);
      Move::release(t);
      if constexpr (C != Scope::global)
        phase ^= 1;
    }
  }
  template <bool Send, int S, int F>
  __device__ __forceinline__ void exchange(int from, int to, int plane, ctrl::Division d,
                                           float (&acc)[S][F], int &phase) const {
    switch (
        channel(from, to, d.line.groups, d.line.cluster, sizeof(acc) * threadsPerGroup, pushMax)) {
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
    // Static owners are not ordered with respect to line owners. A
    // per-expert publication cannot block the sender on another seed.
    if ((cmd.flags & l1::Prefix) || ((cmd.flags & l1::Head) && (cmd.flags & l1::Last))) {
      int index = 2 * d.grid * d.line.groups + cmd.expert;
      l1::Transfer t{
          global + index * stride,   nullptr, nullptr, counters, uint32_t(eventBase + index), 0,
          worker % d.line.groups + 1};
      using Move = l1::StateTransfer<Scope::global>;
      if (cmd.flags & l1::Prefix) {
        Move::send(t, acc);
        return false;
      }
      Move::recv_add(t, acc, 0);
    }
    if (!(cmd.flags & l1::Last)) {
      int end = d.split(worker + 1) + d.line.pages - cmd.page - cmd.pages;
      int owner = worker + 1;
      while (d.split(owner + 1) < end)
        ++owner;
      exchange<true>(worker, owner, plane, d, acc, phase);
      return false;
    }
    int firstPage = cmd.flags & l1::Head ? d.line.prefix : 0;
    if (cmd.page > firstPage) {
      int start = d.split(worker) - cmd.page + firstPage;
      int first = worker - 1;
      while (first > 0 && d.split(first) > start)
        --first;
      // The owner's own registers are first, then increasing K.
      for (int i = first; i < worker; ++i)
        if (d.split(i + 1) > d.split(i))
          exchange<false>(i, worker, plane, d, acc, phase);
    }
    return true;
  }
};
} // namespace jq::l2::xform
