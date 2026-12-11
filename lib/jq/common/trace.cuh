#pragma once

#include "jq/l0/time.cuh"

#ifdef JQ_KERNEL_TRACE
namespace jq {
struct TraceRecord {
  uint64_t begin, end;
  uint16_t sm, warp, kind, phase;
  uint32_t seq, aux;
};
static_assert(sizeof(TraceRecord) == 32);

struct TraceWriter {
  TraceRecord *shard;
  uint32_t capacity;

  __device__ __forceinline__ void reset() const { *reinterpret_cast<uint32_t *>(shard) = 0; }

  __device__ __forceinline__ void emit(uint64_t start, uint16_t warp, uint16_t kind, uint16_t phase,
                                       uint32_t sequence) const {
    auto *count = reinterpret_cast<uint32_t *>(shard);
    if (*count >= capacity) {
      *count |= 0x80000000;
      return;
    }
    shard[*count + 1] = {
        start, l0::globaltimer_ns(), static_cast<uint16_t>(blockIdx.x), warp, kind, phase, sequence,
        0};
    ++*count;
  }
};
} // namespace jq
#endif
