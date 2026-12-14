#pragma once
#include "jq/common/types.cuh"
#include "jq/l0/async.cuh"
#include "jq/l0/cluster.cuh"
#include "jq/l0/mbarrier.cuh"
#include "jq/l0/remote.cuh"
#include "jq/l0/sync.cuh"
#include "jq/l1/counters.cuh"

namespace jq::l1 {
enum class Channel { cta, cluster, global };

// A worker can send at most one trailing interval per line. The receiver
// serializes incoming intervals into a single tile by granting one credit.
struct Signals {
  uint64_t ready, full, released;
  __device__ __forceinline__ void init() {
    l0::mbar_init(&ready, 1);
    l0::mbar_init(&full, 1);
    l0::mbar_init(&released, 1);
  }
};

struct Transfer {
  float *slot;
  Signals *sender, *owner;
  Counters counters;
  uint32_t index;
  int peer, barrier;
  bool self = false;
};

template <Channel C> struct StateTransfer {
  static constexpr bool remote = C == Channel::cluster, global = C == Channel::global;
  static constexpr reg::OpTraits kTraits{
      .name = global   ? "move_global"
              : remote ? "move_cluster"
                       : "move_cta",
      .cls = "sync",
      .role = "compute",
      .header = "jq/l1/state_transfer.cuh",
      .cpp = global   ? "jq::l1::StateTransfer<jq::l1::Channel::global>"
             : remote ? "jq::l1::StateTransfer<jq::l1::Channel::cluster>"
                      : "jq::l1::StateTransfer<jq::l1::Channel::cta>",
      .requirements =
          remote ? R"({"cluster.dsmem":true,"sync.remote_arrive":true,"copy.st_async":true})"
                 : "{}",
      .implements = global   ? "jq_warp.move.global"
                    : remote ? "jq_warp.move.cluster"
                             : "jq_warp.move.cta",
      .templ = ""};
  __device__ __forceinline__ static void signal(uint64_t *p, int peer) {
    if constexpr (remote)
      l0::remote_arrive(l0::mapa(p, peer));
    else
      l0::mbar_arrive(p);
  }
  __device__ __forceinline__ static void wait(uint64_t *p, int phase) {
    if constexpr (remote) {
      while (!l0::cluster_try_wait(p, phase)) {
      }
    } else
      l0::mbar_wait_parity(p, phase);
  }
  template <int S, int F>
  __device__ __forceinline__ static void send(const Transfer &t, const float (&acc)[S][F]) {
    static_assert(F % 4 == 0);
    int tid = threadIdx.x % threadsPerGroup;
    if constexpr (!global) {
      if (!tid && !t.self)
        wait(&t.sender->ready, 0);
      l0::named_bar_sync(t.barrier, threadsPerGroup);
    }
#pragma unroll
    for (int s = 0; s < S; ++s)
#pragma unroll
      for (int i = 0; i < F; i += 4) {
        auto *dst = t.slot + (s * F + i) * threadsPerGroup + tid * 4;
        const auto *src = acc[s] + i;
        if constexpr (remote)
          l0::st_async(l0::mapa(dst, t.peer),
                       make_uint4(__float_as_uint(src[0]), __float_as_uint(src[1]),
                                  __float_as_uint(src[2]), __float_as_uint(src[3])),
                       l0::mapa(&t.owner->full, t.peer));
        else
          *reinterpret_cast<float4 *>(dst) = make_float4(src[0], src[1], src[2], src[3]);
      }
    l0::named_bar_sync(t.barrier, threadsPerGroup);
    if (!tid) {
      if constexpr (global)
        t.counters.notify(t.index);
      else {
        if constexpr (!remote)
          l0::mbar_arrive(&t.owner->full);
        if (!t.self)
          wait(&t.sender->released, 0);
      }
    }
    l0::named_bar_sync(t.barrier, threadsPerGroup);
  }
  template <int S, int F>
  __device__ __forceinline__ static void recv_add(const Transfer &t, float (&acc)[S][F],
                                                  int phase) {
    int tid = threadIdx.x % threadsPerGroup;
    if (!tid) {
      if constexpr (global)
        t.counters.wait(t.index, 1);
      else {
        if constexpr (remote)
          l0::mbar_arrive_expect_tx(&t.owner->full, S * F * threadsPerGroup * sizeof(float));
        signal(&t.sender->ready, t.peer);
        wait(&t.owner->full, phase);
      }
    }
    l0::named_bar_sync(t.barrier, threadsPerGroup);
#pragma unroll
    for (int s = 0; s < S; ++s)
#pragma unroll
      for (int i = 0; i < F; i += 4) {
        auto *src = t.slot + (s * F + i) * threadsPerGroup + tid * 4;
        float4 v = *reinterpret_cast<const float4 *>(src);
        acc[s][i] += v.x;
        acc[s][i + 1] += v.y;
        acc[s][i + 2] += v.z;
        acc[s][i + 3] += v.w;
      }
  }
  __device__ __forceinline__ static void release(const Transfer &t) {
    if constexpr (!global) {
      l0::named_bar_sync(t.barrier, threadsPerGroup);
      if (threadIdx.x % threadsPerGroup == 0)
        signal(&t.sender->released, t.peer);
    }
  }
};
} // namespace jq::l1
