#pragma once
#include "jq/l0/time.cuh"
#include <cuda/atomic>

namespace jq::l1 {
struct alignas(64) Progress {
  uint64_t cost, time;
  uint32_t completed, issued, idle;

  // Single writer. Telemetry is advisory. Only ownership CAS commits a move.
  template <class T> using Field = cuda::atomic_ref<T, cuda::thread_scope_device>;
  __device__ void publish(uint64_t done, uint32_t count, uint32_t started, bool waiting) {
    Field<uint64_t>(cost).store(done, cuda::memory_order_relaxed);
    Field<uint32_t>(completed).store(count, cuda::memory_order_relaxed);
    Field<uint32_t>(issued).store(started, cuda::memory_order_relaxed);
    Field<uint32_t>(idle).store(waiting, cuda::memory_order_relaxed);
    Field<uint64_t>(time).store(l0::globaltimer_ns(), cuda::memory_order_relaxed);
  }
  __device__ Progress sample() {
    return {Field<uint64_t>(cost).load(cuda::memory_order_relaxed),
            Field<uint64_t>(time).load(cuda::memory_order_relaxed),
            Field<uint32_t>(completed).load(cuda::memory_order_relaxed),
            Field<uint32_t>(issued).load(cuda::memory_order_relaxed),
            Field<uint32_t>(idle).load(cuda::memory_order_relaxed)};
  }
};
static_assert(sizeof(Progress) == 64);
} // namespace jq::l1
