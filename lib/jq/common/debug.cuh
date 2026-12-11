#pragma once

#include "jq/l0/time.cuh"
#include "jq/l1/kernel_abi.h"

#ifdef JQ_KERNEL_DEBUG
namespace jq {
enum class FailureKind : uint32_t { barrier = 1, event, routeId, validTokens };

struct DebugState {
  DebugRecord *record = nullptr;
  uint64_t timeoutNs = 0;
  uint32_t task = 0, seq = 0;

  __device__ __forceinline__ void fail(FailureKind kind, uint32_t index, uint32_t target,
                                       uint32_t observed, uint64_t time) const {
    if (record && atomicCAS(&record->magic, 0u, 1u) == 0u) {
      volatile DebugRecord *out = record;
      out->kind = static_cast<uint32_t>(kind);
      out->sm = blockIdx.x;
      out->warp = threadIdx.x / 32;
      out->task_kind = task;
      out->task_seq = seq;
      out->index = index;
      out->target = target;
      out->observed = observed;
      out->time_ns = time;
      __threadfence_system();
    }
    __trap();
  }
};
} // namespace jq
#endif
