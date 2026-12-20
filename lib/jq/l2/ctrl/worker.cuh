#pragma once
#include "jq/common/trace.cuh"
#include "jq/common/types.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l0/sync.cuh"
#include "jq/l0/wgmma.cuh"
#include "jq/l1/page_pool.cuh"
#include "jq/l1/ready.cuh"

namespace jq::l2::ctrl {
using l1::Item;
using l1::WorkKind;
constexpr unsigned capability(WorkKind kind) { return 1u << unsigned(kind); }

struct Selection {
  Item item;
  bool found, stop;
};

// One elected thread chooses for an executor. The broadcast is also a
// rendezvous before reusing the mailbox for the next decision.
template <int Threads, class Choose>
__device__ __forceinline__ Selection broadcast(Selection &mail, unsigned barrier, Choose choose) {
  auto meet = [&]() {
    if constexpr (Threads == warpSize)
      __syncwarp();
    else
      l0::named_bar_sync(barrier, Threads);
  };
  if (threadIdx.x % Threads == 0)
    mail = choose();
  meet();
  auto result = mail;
  meet();
  return result;
}

template <int Capacity> struct WorkQueues {
  static constexpr unsigned first = unsigned(WorkKind::feed);
  l1::Ready<Capacity> queues[unsigned(WorkKind::control) - first + 1];
  __device__ void init() {
    for (auto &q : queues)
      q.init();
  }
  __device__ bool publish(Item item) { return queues[unsigned(item.kind) - first].push(item); }

  template <class Eligible>
  __device__ __forceinline__ Selection select(unsigned mask, unsigned scan, Eligible ready) {
    Selection result{};
    auto take = [&](WorkKind kind) {
      return (mask & capability(kind)) &&
             queues[unsigned(kind) - first].take(kind == WorkKind::feed ? Capacity : scan, ready,
                                                 result.item);
    };
    result.found = take(WorkKind::feed) || take(WorkKind::chain) || take(WorkKind::combine) ||
                   take(WorkKind::control);
    return result;
  }
};
} // namespace jq::l2::ctrl
