#pragma once

#include "jq/l0/time.cuh"

#ifdef JQ_KERNEL_TRACE
namespace jq {
struct TraceRecord {
  uint64_t begin, end;
  uint16_t sm, warp, kind;
  uint8_t variant, config;
  uint16_t seq, line;
  uint32_t cycles, wait_weight_cycles, wait_act_cycles, wait_event_cycles;
  uint16_t len, dispatch;
};
static_assert(sizeof(TraceRecord) == 48);

struct TraceWriter {
  TraceRecord *shard;
  uint32_t capacity;
  uint32_t waitWeight = 0, waitAct = 0, waitEvent = 0;
  uint16_t dispatch = 0;
  uint64_t beginNs, beginCycle;

  __device__ __forceinline__ void reset() const { *reinterpret_cast<uint32_t *>(shard) = 0; }

  __device__ __forceinline__ void start() {
    waitWeight = waitAct = waitEvent = 0;
    dispatch = 0;
    beginNs = l0::globaltimer_ns();
    beginCycle = clock64();
  }

  __device__ __forceinline__ void emit(uint16_t warp, uint16_t kind, uint8_t variant,
                                       uint8_t config, uint16_t sequence, uint16_t line = 0,
                                       uint32_t len = 0) {
    uint32_t cycles = clock64() - beginCycle;
    auto end = l0::globaltimer_ns();
    auto *count = reinterpret_cast<uint32_t *>(shard);
    if (*count >= capacity) {
      *count |= 0x80000000;
    } else {
      shard[*count + 1] = {beginNs,   end,           static_cast<uint16_t>(blockIdx.x),
                           warp,      kind,          variant,
                           config,    sequence,      line,
                           cycles,    waitWeight,    waitAct,
                           waitEvent, uint16_t(len), dispatch};
      ++*count;
    }
    waitWeight = waitAct = waitEvent = 0;
  }
};
} // namespace jq
#endif
