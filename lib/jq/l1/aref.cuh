#pragma once

#include "jq/l0/cp_async.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l0/mbarrier.cuh"

namespace jq {
template <int Stages> struct PipeState {
  int index = 0;
  uint32_t phase = 0;

  __device__ __forceinline__ void advance() {
    if (++index == Stages) {
      index = 0;
      phase ^= 1;
    }
  }
};

template <int Stages> struct Aref {
  uint8_t *data;
  int stride;
  uint64_t *full;
  uint64_t *empty;

  __device__ __forceinline__ void init(int consumerWarps) const {
    for (int i = 0; i < Stages; ++i) {
      l0::mbar_init(full + i, 1);
      l0::mbar_init(empty + i, consumerWarps);
    }
  }

  __device__ __forceinline__ uint8_t *slot(PipeState<Stages> state) const {
    return data + state.index * stride;
  }

  __device__ __forceinline__ void put_enter(PipeState<Stages> state) const {
    l0::mbar_wait_parity(empty + state.index, state.phase ^ 1);
  }

  __device__ __forceinline__ void put_exit(PipeState<Stages> state) const {
    l0::mbar_arrive(full + state.index);
  }

  __device__ __forceinline__ void put_exit_tx(PipeState<Stages> state, uint32_t bytes) const {
    l0::mbar_arrive_expect_tx(full + state.index, bytes);
  }

  __device__ __forceinline__ void get_enter(PipeState<Stages> state) const {
    l0::mbar_wait_parity(full + state.index, state.phase);
  }

  __device__ __forceinline__ void get_exit(PipeState<Stages> state) const {
    l0::mbar_arrive(empty + state.index);
  }
};

template <int Stages> struct CpAsyncPublisher {
  const Aref<Stages> &channel;
  PipeState<Stages> previous;

  template <int Groups>
  __device__ __forceinline__ void publish(PipeState<Stages> state, int lane) const {
    l0::cp_async_wait<Groups>();
    l0::fence_proxy_async_shared();
    __syncwarp();
    if (lane == 0)
      channel.put_exit(state);
  }

  __device__ __forceinline__ void commit(PipeState<Stages> state, bool first, int lane) {
    l0::cp_async_commit();
    if (!first)
      publish<1>(previous, lane);
    previous = state;
  }

  __device__ __forceinline__ void finish(int lane) const { publish<0>(previous, lane); }
};
} // namespace jq
