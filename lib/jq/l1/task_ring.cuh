#pragma once

#include "jq/l1/kernel_abi.h"
#include "jq/l1/ring.cuh"

namespace jq {
template <int Slots> struct TaskRing {
  l1::WgRing<Slots> channel;
  PipeState<Slots> state;

  __device__ __forceinline__ void put(const TaskDesc &task) {
    channel.put_enter(state);
    *reinterpret_cast<TaskDesc *>(channel.slot(state)) = task;
    channel.put_exit(state);
    state.advance();
  }

  __device__ __forceinline__ TaskDesc get(int lane) {
    channel.get_enter(state);
    TaskDesc result = *reinterpret_cast<const TaskDesc *>(channel.slot(state));
    __syncwarp();
    if (lane == 0)
      channel.get_exit(state);
    state.advance();
    return result;
  }
};
} // namespace jq
