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
  uint16_t expert, row, block, page, pages, flags;
  uint32_t finish;
  uint32_t detail0, detail1;
};
static_assert(sizeof(TraceRecord) == 72);

struct TraceWriter {
  TraceRecord *shard;
  uint32_t capacity;
  uint32_t waitWeight = 0, waitAct = 0, waitEvent = 0;
  uint16_t dispatch = 0;
  uint32_t finishStart = 0;
  uint32_t prediction = 0, base = 0, level = 0, empty = 0, event = 0, ticket = 0;
  const volatile unsigned *estimate = nullptr;
  uint64_t beginNs, beginCycle;

  __device__ __forceinline__ void reset() const { *reinterpret_cast<uint32_t *>(shard) = 0; }

  __device__ __forceinline__ void start() {
    waitWeight = waitAct = waitEvent = 0;
    estimate = nullptr;
    dispatch = 0;
    finishStart = 0;
    prediction = base = level = empty = event = ticket = 0;
    beginNs = l0::globaltimer_ns();
    beginCycle = clock64();
  }

  __device__ __forceinline__ void emit(uint16_t warp, uint16_t kind, uint8_t variant,
                                       uint8_t config, uint16_t sequence, uint16_t line = 0,
                                       uint32_t len = 0, uint16_t expert = 0, uint16_t row = 0,
                                       uint16_t block = 0, uint16_t page = 0, uint16_t pages = 0,
                                       uint16_t flags = 0) {
    uint32_t cycles = clock64() - beginCycle;
    auto end = l0::globaltimer_ns();
    auto *count = reinterpret_cast<uint32_t *>(shard);
    if (*count >= capacity) {
      *count |= 0x80000000;
    } else {
      shard[*count + 1] = {beginNs,
                           end,
                           static_cast<uint16_t>(blockIdx.x),
                           warp,
                           kind,
                           variant,
                           config,
                           sequence,
                           line,
                           cycles,
                           waitWeight,
                           waitAct,
                           waitEvent,
                           uint16_t(len),
                           dispatch,
                           expert,
                           row,
                           block,
                           page,
                           pages,
                           flags,
                           finishStart ? cycles - finishStart : level,
                           estimate ? *estimate : prediction + ticket + empty,
                           base + event};
      ++*count;
    }
    waitWeight = waitAct = waitEvent = 0;
  }
};
} // namespace jq
#endif
